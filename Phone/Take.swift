import AVFoundation
import CoreMotion
import Foundation

/// Each color track keeps the camera's presentation timestamps. Events use the
/// host monotonic clock, the same timebase as Core Motion's sensor timestamps.
final class RecordingTrack {
    let movie: AVAssetWriter
    let input: AVAssetWriterInput
    var mic: AVAssetWriterInput?
    let angle:Int
    init(url:URL,pair:CameraPair,audio:Bool,fps:Int) throws {
        movie=try AVAssetWriter(outputURL:url,fileType:.mov)
        let w=Int(pair.dims.width),h=Int(pair.dims.height)
        let bitrate=pair.isFront ? (w>=3840 ? 65_000_000:28_000_000) : (w>=1280 ? 8_000_000:4_000_000)
        let settings:[String:Any]=[
            AVVideoCodecKey:AVVideoCodecType.hevc,AVVideoWidthKey:w,AVVideoHeightKey:h,
            AVVideoCompressionPropertiesKey:[AVVideoAverageBitRateKey:bitrate,
                                            AVVideoExpectedSourceFrameRateKey:fps,
                                            AVVideoMaxKeyFrameIntervalKey:fps,
                                            AVVideoAllowFrameReorderingKey:false]
        ]
        guard movie.canApply(outputSettings:settings,forMediaType:.video) else{throw RigError("Cannot encode the \(pair.rgbName) camera at this size.")}
        input=AVAssetWriterInput(mediaType:.video,outputSettings:settings)
        input.expectsMediaDataInRealTime=true
        angle=pair.captureAngle
        let r=CGAffineTransform(rotationAngle:CGFloat(angle)*CGFloat.pi/180)
        let box=CGRect(x:0,y:0,width:w,height:h).applying(r).standardized
        input.transform=r.concatenating(.init(translationX:-box.minX,y:-box.minY))
        input.mediaTimeScale=60000
        guard movie.canAdd(input) else {throw RigError("Cannot create a video track.")}
        movie.add(input)
        if audio {
            let a=AVAssetWriterInput(mediaType:.audio,outputSettings:[
                AVFormatIDKey:kAudioFormatMPEG4AAC,AVNumberOfChannelsKey:1,
                AVSampleRateKey:48000, AVEncoderBitRateKey:128000])
            a.expectsMediaDataInRealTime=true
            guard movie.canAdd(a) else {throw RigError("Cannot add a voice track. Turn off the microphone and retry.")}
            movie.add(a);mic=a
        }
        movie.movieFragmentInterval=CMTime(seconds:1,preferredTimescale:600)
        guard movie.startWriting() else {throw movie.error ?? RigError("Could not open the movie writer.")}
    }
    func start(_ pts:CMTime){
        if !sessionStarted {
            sessionStarted=true
            movie.startSession(atSourceTime:pts)
        }
    }
    private var sessionStarted=false
    private var appended=0
    func recordFrame(){appended+=1}
    func close(_ completion:@escaping (String?)->Void) {
        guard movie.status == .writing else {completion(movie.error?.localizedDescription ?? "Video writer stopped unexpectedly.");return}
        guard sessionStarted && appended > 0 else {
            movie.cancelWriting()
            completion(nil)
            return
        }
        input.markAsFinished()
        mic?.markAsFinished()
        movie.finishWriting { [movie] in completion(movie.status == .completed ? nil : (movie.error?.localizedDescription ?? "Could not finalize the movie.")) }
    }
}

final class StreamFile {
    let handle:FileHandle
    private(set) var offset=0
    init(_ url:URL) throws {
        guard FileManager.default.createFile(atPath:url.path,contents:nil) else {throw RigError("Could not open \(url.lastPathComponent).")}
        handle=try FileHandle(forWritingTo:url)
    }
    func write(_ b:Data) throws {try handle.write(contentsOf:b);offset+=b.count}
    func flush() throws {try handle.synchronize();try handle.close()}
}

final class Take {
    let folder:URL
    let front,rear:RecordingTrack
    let files:[String:StreamFile]
    let log:StreamFile
    var counts=[String:Int]()
    var drops=[String:Int]()
    var first:CMTime?
    var t0:Double?
    var last:Double=0
    var started=Date()
    var summary:[String:Any]
    var prior=[String:Double]()
    var totalWritten:Int {files.values.map{$0.offset}.reduce(0,+)+log.offset}
    private var batch=Data()
    private var calibrated=Set<String>()
    private var completed=false

    init(rig:CaptureRig,root:URL) throws {
        let fmt=DateFormatter()
        fmt.locale=Locale(identifier:"en_US_POSIX")
        fmt.dateFormat="yyyy-MM-dd HH.mm.ss"
        let name="Take "+fmt.string(from:Date())+" "+UUID().uuidString.prefix(4)
        folder=root.appendingPathComponent(name,isDirectory:true)
        let fm=FileManager.default
        try fm.createDirectory(at:folder,withIntermediateDirectories:true)
        var dir=folder
        var settings=URLResourceValues()
        settings.isExcludedFromBackup=true
        try? dir.setResourceValues(settings)
        log=try StreamFile(folder.appendingPathComponent("events.jsonl"))
        files=try ["TrueDepth":StreamFile(folder.appendingPathComponent("TrueDepth.f16")),
                   "LiDAR":StreamFile(folder.appendingPathComponent("LiDAR.f16"))]
        front=try RecordingTrack(url:folder.appendingPathComponent("front.mov"),pair:rig.front,audio:rig.microphone != nil,fps:rig.choice.fps)
        rear=try RecordingTrack(url:folder.appendingPathComponent("rear.mov"),pair:rig.rear,audio:false,fps:rig.choice.fps)
        summary=rig.info
        summary["format"]="DepthStage/1"
        summary["clock"]="host seconds"
        summary["depthEncoding"]="little-endian Float16 meters, row major, no padding"
        summary["intrinsics"]="fx fy cx cy in native unrotated pixels"
        summary["created"]=ISO8601DateFormatter().string(from:started)
        summary["state"]="recording"
        for pair in [rig.front,rig.rear] {
            var info=pair.info
            info["rotateCW"]=(pair.isFront ? front:rear).angle
            summary[pair.rgbName]=info
        }
        try save()
    }
    func save() throws {
        let json=try JSONSerialization.data(withJSONObject:summary,options:[.prettyPrinted,.sortedKeys])
        try json.write(to:folder.appendingPathComponent("take.json"),options:.atomic)
    }
    func dropped(_ stream:String){drops[stream,default:0]+=1}
    func emit(_ label:String,_ t:Double,_ fields:[String:Any]) throws {
        guard !completed,t.isFinite else{return}
        var row=fields
        row["kind"]=label
        row["t"]=t
        row["i"]=counts[label,default:0]
        if let prev=prior[label],t<=prev {dropped(label+".outOfOrder");return}
        prior[label]=t
        batch.append(try JSONSerialization.data(withJSONObject:row))
        batch.append(10)
        if batch.count>32768 {try log.write(batch);batch.removeAll(keepingCapacity:true)}
        counts[label,default:0]+=1
    }
    func color(_ pair:CameraPair,_ sample:CMSampleBuffer,_ t:Double) throws {
        let pts=CMSampleBufferGetPresentationTimeStamp(sample)
        guard t.isFinite && pts.isNumeric else{return}
        if first == nil {
            guard pair.isFront else{return}
            first=pts;t0=t;last=t
            front.start(pts);rear.start(pts)
        }
        guard let first,pts>=first else{return}
        let track=pair.isFront ? front:rear
        if track.movie.status == .failed {throw track.movie.error ?? RigError("Movie writer failed.")}
        guard track.input.isReadyForMoreMediaData else{dropped(pair.rgbName);return}
        guard track.input.append(sample) else{throw track.movie.error ?? RigError("Failed to encode a frame.")}
        track.recordFrame()
        let c=pair.camera
        let wb=c.deviceWhiteBalanceGains
        var row:[String:Any]=["pts":(pts-first).seconds,"iso":c.iso,
                              "exposure":c.exposureDuration.seconds,"focus":c.lensPosition,
                              "wb":[wb.redGain,wb.greenGain,wb.blueGain]]
        if let intr=matrixFromVideo(sample){row["K"]=intr}
        if let pb=CMSampleBufferGetImageBuffer(sample) {
            row["w"]=CVPixelBufferGetWidth(pb);row["h"]=CVPixelBufferGetHeight(pb)
        }
        try emit(pair.rgbName,t,row)
        if pair.isFront {last=t}
    }
    func audio(_ sample:CMSampleBuffer) throws {
        guard let first,let a=front.mic, CMSampleBufferGetPresentationTimeStamp(sample)>=first else{return}
        if !a.isReadyForMoreMediaData {dropped("audio");return}
        guard a.append(sample) else{throw front.movie.error ?? RigError("Could not encode sound.")}
        counts["audio",default:0]+=1
    }
    func depth(_ pair:CameraPair,_ depth:AVDepthData,_ t:Double) throws {
        let key=pair.depthName
        guard let t0,t>=t0,t.isFinite,let file=files[key] else {return}
        if let prev=prior[key],t<=prev {dropped(key+".outOfOrder");return}
        let metric=depth.depthDataType==kCVPixelFormatType_DepthFloat16 ? depth:depth.converting(toDepthDataType:kCVPixelFormatType_DepthFloat16)
        let b=metric.depthDataMap
        let w=CVPixelBufferGetWidth(b),h=CVPixelBufferGetHeight(b),step=CVPixelBufferGetBytesPerRow(b)
        guard CVPixelBufferLockBaseAddress(b,.readOnly)==kCVReturnSuccess else {dropped(key);return}
        defer {CVPixelBufferUnlockBaseAddress(b,.readOnly)}
        guard let p=CVPixelBufferGetBaseAddress(b)?.assumingMemoryBound(to:UInt8.self) else {dropped(key);return}
        let offset=file.offset
        if step==2*w {
            try file.write(Data(bytesNoCopy:UnsafeMutableRawPointer(p),count:step*h,deallocator:.none))
        } else {
            var buffer=Data(capacity:w*h*2)
            for j in 0..<h {buffer.append(p.advanced(by:j*step),count:w*2)}
            try file.write(buffer)
        }
        var row:[String:Any]=["offset":offset,"w":w,"h":h,"filtered":depth.isDepthDataFiltered,"accuracy":depth.depthDataAccuracy.rawValue,"quality":depth.depthDataQuality.rawValue]
        if let cal=metric.cameraCalibrationData {
            let dims=cal.intrinsicMatrixReferenceDimensions
            let k=matrix33(cal.intrinsicMatrix)
            let sx=Float(w)/Float(dims.width),sy=Float(h)/Float(dims.height)
            row["K"]=[k[0]*sx,k[1]*sy,k[2]*sx,k[3]*sy]
            if calibrated.insert(key).inserted {
                var info:[String:Any]=["K":k,"size":[Int(dims.width),Int(dims.height)],"extrinsicMM":matrix34(cal.extrinsicMatrix),
                    "center":[cal.lensDistortionCenter.x,cal.lensDistortionCenter.y],"pixelSizeMM":cal.pixelSize]
                info["distortion"]=cal.lensDistortionLookupTable?.base64EncodedString()
                info["inverseDistortion"]=cal.inverseLensDistortionLookupTable?.base64EncodedString()
                summary[key+"Calibration"]=info
            }
        }
        try emit(key,t,row)
    }
    func finish(reason:String?,completion:@escaping (URL,String?)->Void) {
        guard !completed else{return}
        completed=true
        var notes=[String]()
        if let reason {notes.append(reason)}
        do {try log.write(batch);try log.flush();for file in files.values{try file.flush()}}
        catch {notes.append(error.localizedDescription)}
        summary["t0"]=t0
        summary["seconds"]=max(0,last-(t0 ?? last))
        summary["counts"]=counts
        summary["dropped"]=drops
        if first==nil{
            front.movie.cancelWriting();rear.movie.cancelWriting()
            notes.append("No front video frames were received.")
        }
        for key in ["front","rear","TrueDepth","LiDAR","motion"] where counts[key,default:0]<2 {
            notes.append("Missing \(key) samples.")
        }
        if front.mic != nil && counts["audio",default:0]==0 {notes.append("No microphone samples were received.")}
        let done={ [self] (messages:[String]) in
            var messages=messages
            summary["state"]=messages.isEmpty ? "complete":"partial"
            summary["issues"]=messages
            do {try save()} catch {messages.append(error.localizedDescription)}
            completion(folder,messages.isEmpty ? nil:messages.joined(separator:" "))
        }
        if first==nil {done(notes);return}
        front.close { [self] msg1 in
            rear.close { msg2 in done(notes+[msg1,msg2].compactMap{$0}) }
        }
    }
}
