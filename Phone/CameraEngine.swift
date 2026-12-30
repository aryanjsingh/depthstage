import AVFoundation
import CoreMotion
import CoreImage
import Foundation
import UIKit

enum Monitor: String, CaseIterable, Identifiable {
    case person = "Selfie", face = "TrueDepth", room = "Room", lidar = "LiDAR"
    var id:String {rawValue}
    var front:Bool {self == .person || self == .face}
    var depth:Bool {self == .face || self == .lidar}
}
struct Live {
    var active=false, ready=false, recording=false, finishing=false, sound=false, busy=false
    var title="Ready to check", hint="Preview both cameras to check their depth feeds."
    var size="", elapsed=0.0
    var rates=[String:Int]()
    var coverage=[String:Double]()
    var saved=[String:Int]()
    var level=0.0
    var error:String?
    var item:URL?
    var hardwareCost=0.0, pressure=0.0
    var profile=0
    var shutterMS=0.0, iso=0.0
}

/// All capture callbacks, writer changes and motion callbacks are serialized.
/// Only reduced preview images and health summaries cross to SwiftUI.
final class CameraEngine:NSObject,AVCaptureDataOutputSynchronizerDelegate,AVCaptureAudioDataOutputSampleBufferDelegate {
    private let q=DispatchQueue(label:"depthstage.capture",qos:.userInitiated)
    private lazy var motions:OperationQueue = {
        let queue=OperationQueue();queue.maxConcurrentOperationCount=1;queue.underlyingQueue=q;queue.qualityOfService = .userInitiated
        return queue
    }()
    private let cm=CMMotionManager()
    private let ci=CIContext(options:[.cacheIntermediates:false])
    private var rig:CaptureRig?
    private var take:Take?
    private var timer:DispatchSourceTimer?
    private var tokens=[NSObjectProtocol]()
    private var state=Live()
    private var channel=Monitor.person
    private var history=[String:[Double]]()
    private var coverageTime=[String:Double]()
    private var total=[String:Int]()
    private var discarded=[String:Int]()
    private var attempts=[String]()
    private var lastDiagnostic=0.0,lastDrawing=0.0,lastDisk=0.0,opened=0.0
    private var lastAngles=[String:Int]()
    private var drawing=false
    private var frameShown=0
    private var recordingStart=0.0
    private var timestamp:Double {CMClockGetTime(CMClockGetHostTimeClock()).seconds}
    private var writerBusy=false
    private var high=false, wantsSound=false, crispShutter=false, startIndex=0
    private var warmup=0
    var onState:((Live)->Void)?
    var onImage:((CGImage?)->Void)?

    func monitor(_ what:Monitor){q.async{self.channel=what;self.lastDrawing=0;self.draw(nil)}}
    func open(high:Bool,sound:Bool,crispShutter:Bool=false){
        q.async{
            guard self.rig==nil && !self.writerBusy else{return}
            self.high=high;self.wantsSound=sound;self.crispShutter=crispShutter;self.startIndex=0;self.attempts=[]
            self.setup()
        }
    }
    func stop(){q.async{self.shutdown(note:nil)}}
    func toggleRecord(){q.async{if self.take==nil {self.begin()} else {self.finish(nil)}}}
    private func publish(){
        let s=state
        DispatchQueue.main.async{[weak self] in self?.onState?(s)}
    }
    private func draw(_ image:CGImage?){
        drawing=true
        DispatchQueue.main.async{[weak self] in
            self?.onImage?(image)
            self?.q.async{[weak self] in self?.drawing=false}
        }
    }
    private func fail(_ msg:String) {
        shutdown(note:msg)
    }
    private func setup(){
        guard AVCaptureDevice.authorizationStatus(for:.video) == .authorized else{fail("Allow camera access in Settings, then reopen the preview.");return}
        state=Live();state.busy=true;state.title="Connecting cameras";state.hint="Checking the front and rear depth sensors.";publish()
        let options=Choice.list(high:high)
        while startIndex<options.count {
            let choice=options[startIndex];startIndex+=1
            do {
                let newRig=try CaptureRig(choice,sound:wantsSound,crispShutter:crispShutter)
                rig=newRig
                state.hardwareCost=Double(newRig.session.hardwareCost)
                state.pressure=Double(newRig.session.systemPressureCost)
                attempts.append("\(choice.label) connected at cost \(newRig.session.hardwareCost), pressure \(newRig.session.systemPressureCost)")
                newRig.front.sync.setDelegate(self,queue:q)
                newRig.rear.sync.setDelegate(self,queue:q)
                newRig.microphone?.setSampleBufferDelegate(self,queue:q)
                observe(newRig)
                newRig.session.startRunning()
                guard newRig.session.isRunning else{throw RigError("iOS could not start both cameras.")}
                startMotion()
                history=[:];total=[:];discarded=[:];lastAngles=[:];coverageTime=[:]
                opened=timestamp;warmup=0
                state.busy=false;state.active=true;state.title="Checking depth";state.sound=(newRig.microphone != nil)
                state.hint="Keep the back camera clear and face the screen."
                state.size="\(choice.front==3840 ? "4K" : (choice.front==1920 ? "HD" : "720p")) · \(choice.fps)"
                state.profile=choice.front
                let pulse=DispatchSource.makeTimerSource(queue:q)
                pulse.schedule(deadline:.now()+0.3,repeating:0.25)
                pulse.setEventHandler{[weak self] in self?.health()}
                timer=pulse;pulse.resume();report();publish()
                return
            } catch {
                attempts.append(choice.label+" "+error.localizedDescription)
                removeRig()
            }
        }
        fail("No dual-depth format started. "+(attempts.last ?? "Check camera permissions."))
    }
    private func observe(_ r:CaptureRig){
        let center=NotificationCenter.default
        tokens.append(center.addObserver(forName:AVCaptureSession.runtimeErrorNotification,object:r.session,queue:nil){[weak self,weak r] n in
            let detail=(n.userInfo?[AVCaptureSessionErrorKey] as? NSError)?.localizedDescription ?? "Camera error. Reopen preview to continue."
            self?.q.async { [weak self,weak r] in
                guard let self,let r,self.rig===r else{return}
                self.attempts.append(detail)
                if self.take==nil && self.startIndex<Choice.list(high:self.high).count && !self.writerBusy {
                    self.removeRig();self.setup()
                } else {self.fail(detail)}
            }
        })
        tokens.append(center.addObserver(forName:AVCaptureSession.wasInterruptedNotification,object:r.session,queue:nil){[weak self,weak r] _ in
            self?.q.async { [weak self,weak r] in
                guard let self,let r,self.rig===r else{return}
                if self.take != nil {
                    self.finish("Camera interrupted. The partial recording was saved.")
                } else {
                    self.state.ready=false
                    self.state.title="Paused"
                    self.state.hint="Camera interrupted — returning automatically."
                    self.publish()
                }
            }
        })
        tokens.append(center.addObserver(forName:AVCaptureSession.interruptionEndedNotification,object:r.session,queue:nil){[weak self,weak r] _ in
            self?.q.async { [weak self,weak r] in
                guard let self,let r,self.rig===r else{return}
                self.warmup=0
                self.state.title="Resuming sensors"
                self.state.hint="Checking TrueDepth and LiDAR streams."
                self.publish()
            }
        })
    }
    private func removeRig(){
        timer?.cancel();timer=nil
        for t in tokens{NotificationCenter.default.removeObserver(t)}
        tokens=[]
        cm.stopDeviceMotionUpdates();cm.stopGyroUpdates();cm.stopAccelerometerUpdates();cm.stopMagnetometerUpdates()
        rig?.close();rig=nil
    }
    private func shutdown(note:String?){
        if take != nil {finish(note)}
        if let note {attempts.append(note)}
        report()
        removeRig();draw(nil)
        state.active=false;state.ready=false;state.busy=false;state.recording=false
        state.title=note==nil ? "Preview off":"Camera unavailable"
        state.hint=note ?? "Your recordings stay on this iPhone."
        state.error=note;state.rates=[:];state.coverage=[:];publish()
    }
    private func tick(_ label:String) {
        total[label,default:0]+=1
        let now=timestamp
        history[label,default:[]].append(now)
        if history[label,default:[]].count>240 {history[label]?.removeFirst(80)}
    }
    private func drop(_ label:String) {
        discarded[label,default:0]+=1;take?.dropped(label)
    }
    private func report(){
        var doc:[String:Any]=["session":state.active,"ready":state.ready,"recording":state.recording,"finishing":state.finishing,"update":Date().timeIntervalSince1970,"attempts":attempts,"received":total,"rate":state.rates,"drops":discarded,"saved":state.saved,"degrees":lastAngles,"seconds":state.elapsed,"hardwareCost":state.hardwareCost,"pressure":state.pressure]
        doc["estimatedValidFraction"]=state.coverage
        if let r=rig {doc["rig"]=r.info}
        if let msg=state.error{doc["error"]=msg}
        do {try JSONSerialization.data(withJSONObject:doc,options:[.prettyPrinted,.sortedKeys]).write(to:URL.store.appendingPathComponent("Health.json"),options:.atomic)} catch { }
    }
    private func diskAvailable()->Int64{
        (try? URL.store.resourceValues(forKeys:[.volumeAvailableCapacityForImportantUsageKey]).volumeAvailableCapacityForImportantUsage) ?? Int64.max
    }
    private func health(){
        guard let r=rig else{return}
        let now=timestamp
        state.shutterMS=r.front.camera.exposureDuration.seconds*1000.0
        state.iso=Double(r.front.camera.iso)
        for key in Array(history.keys) {
            let recent=(history[key] ?? []).filter{now-$0<=1.0}
            history[key]=recent
            state.rates[key]=recent.count
        }
        let needed=["front","rear","TrueDepth","LiDAR","motion"] + (r.microphone != nil ? ["audio"]:[])
        let absent=needed.filter{key in
            (state.rates[key] ?? 0)<(key=="motion" ? 5:3) || now-(history[key]?.last ?? 0)>0.55
        }
        if absent.isEmpty {warmup+=1} else{warmup=0}
        state.ready=warmup>=2 && !writerBusy
        if let take {
            state.elapsed=take.t0.map{max(0,take.last-$0)} ?? 0
            state.saved=take.counts
            state.title="Recording"
            state.hint=absent.isEmpty ? "Both depth streams active" : "Waiting for "+absent.joined(separator:", ")
            if !absent.isEmpty && now-recordingStart>1.4 && absent.contains(where:{now-(history[$0]?.last ?? 0)>1.05}) {
                finish("A required sensor stopped. The partial recording was kept.");return
            }
            if now-lastDisk>2 {
                lastDisk=now
                if diskAvailable()<350_000_000 {finish("Low storage. The recording was stopped.");return}
            }
        } else if !writerBusy {
            if state.ready {
                state.title="Ready"
                state.hint=state.sound ? "TrueDepth, LiDAR and motion are live." : "Depth and motion are live. Sound is off."
            }else if !absent.isEmpty {
                state.title="Checking sensors";state.hint="Waiting for "+absent.joined(separator:", ")
                if now-opened>7 && state.item==nil && state.error==nil {
                    attempts.append("Timed out waiting for "+absent.joined(separator:", "))
                    removeRig()
                    if startIndex<Choice.list(high:high).count {setup()}else{fail("No stable dual stream. "+(attempts.last ?? ""))}
                    return
                }
            }
        }
        if ProcessInfo.processInfo.thermalState == .critical {fail("Let the phone cool down before continuing.");return}
        if now-lastDiagnostic>1.0 {lastDiagnostic=now;report()}
        publish()
    }
    private func begin(){
        guard let r=rig,state.ready,!writerBusy,take==nil else{return}
        guard diskAvailable()>700_000_000 else {state.error="Free at least 700 MB before recording.";publish();return}
        do {
            take=try Take(rig:r,root:URL.store)
            state.item=nil;state.error=nil;state.recording=true;state.elapsed=0;state.saved=[:]
            recordingStart=timestamp;state.title="Recording";publish()
        } catch {state.error=error.localizedDescription;publish()}
    }
    private func finish(_ reason:String?) {
        guard let item=take else{return}
        take=nil;writerBusy=true
        state.ready=false;state.recording=false;state.finishing=true;state.title="Saving take"
        state.saved=item.counts;state.elapsed=max(0,item.last-(item.t0 ?? item.last))
        publish();report()
        item.finish(reason:reason){[weak self] url,issue in
            self?.q.async{[weak self] in
                guard let self else{return}
                self.writerBusy=false;self.state.finishing=false
                self.state.item=url;self.state.error=issue
                self.state.title=issue==nil ? "Take saved":"Review take"
                self.state.hint=issue ?? "Open Takes to play or share the folder."
                self.report();self.publish()
            }
        }
    }
    private func motion(_ name:String,_ t:Double,_ values:[Double]) {
        guard rig != nil else{return}
        tick(name)
        guard let take,let start=take.t0,t>=start,values.allSatisfy({$0.isFinite}) else{return}
        do {try take.emit(name,t,["v":values])} catch {finish(error.localizedDescription)}
    }
    private func startMotion(){
        cm.deviceMotionUpdateInterval=1.0/100
        cm.gyroUpdateInterval=1.0/100
        cm.accelerometerUpdateInterval=1.0/100
        cm.magnetometerUpdateInterval=1.0/20
        if cm.isDeviceMotionAvailable {
            cm.startDeviceMotionUpdates(using:.xArbitraryZVertical,to:motions){[weak self] d,_ in
                guard let d else{return}
                let a=d.attitude.quaternion,g=d.gravity,r=d.rotationRate,u=d.userAcceleration
                self?.motion("motion",d.timestamp,[a.x,a.y,a.z,a.w,g.x,g.y,g.z,r.x,r.y,r.z,u.x,u.y,u.z])
            }
        }
        if cm.isGyroAvailable {cm.startGyroUpdates(to:motions){[weak self] d,_ in
            guard let d else{return};let r=d.rotationRate;self?.motion("gyro",d.timestamp,[r.x,r.y,r.z])
        }}
        if cm.isAccelerometerAvailable {cm.startAccelerometerUpdates(to:motions){[weak self] d,_ in
            guard let d else{return};let a=d.acceleration;self?.motion("accel",d.timestamp,[a.x,a.y,a.z])
        }}
        if cm.isMagnetometerAvailable {cm.startMagnetometerUpdates(to:motions){[weak self] d,_ in
            guard let d else{return};let a=d.magneticField;self?.motion("mag",d.timestamp,[a.x,a.y,a.z])
        }}
    }
    func dataOutputSynchronizer(_ synchronizer:AVCaptureDataOutputSynchronizer,didOutput collection:AVCaptureSynchronizedDataCollection) {
        guard let r=rig else{return}
        let pair:CameraPair
        if synchronizer===r.front.sync {pair=r.front}
        else if synchronizer===r.rear.sync {pair=r.rear}
        else {return}
        let angle=pair.captureAngle
        lastAngles[pair.rgbName]=angle
        let now=timestamp
        let drawFrame=channel.front==pair.isFront && !drawing && now-lastDrawing > (channel.depth ? 1.0/12:1.0/24)
        do {
            if let rgb=collection.synchronizedData(for:pair.video) as? AVCaptureSynchronizedSampleBufferData {
                if rgb.sampleBufferWasDropped {drop(pair.rgbName)}
                else {
                    let s=rgb.sampleBuffer
                    tick(pair.rgbName)
                    try take?.color(pair,s,r.host(CMSampleBufferGetPresentationTimeStamp(s)))
                    if drawFrame && !channel.depth, let b=CMSampleBufferGetImageBuffer(s) {
                        show(CIImage(cvPixelBuffer:b),angle:angle)
                    }
                }
            }
            if let dd=collection.synchronizedData(for:pair.depth) as? AVCaptureSynchronizedDepthData {
                if dd.depthDataWasDropped{drop(pair.depthName)}
                else {
                    tick(pair.depthName)
                    try take?.depth(pair,dd.depthData,r.host(dd.timestamp))
                    let key=pair.depthName
                    if now-(coverageTime[key] ?? 0) >= 0.20 {
                        coverageTime[key]=now
                        if let fraction=DepthCoverage.fraction(dd.depthData) {
                            state.coverage[key]=0.36*(state.coverage[key] ?? fraction)+0.64*fraction
                        } else {state.coverage[key]=nil}
                    }
                    if drawFrame && channel.depth, let heat=depthImage(dd.depthData.depthDataMap,isFront:pair.isFront) {
                        show(heat,angle:angle)
                    }
                }
            }
        } catch {finish(error.localizedDescription)}
    }
    func captureOutput(_ output:AVCaptureOutput,didOutput sampleBuffer:CMSampleBuffer,from connection:AVCaptureConnection){
        guard output === rig?.microphone else{return}
        tick("audio")
        do {try take?.audio(sampleBuffer)} catch{finish(error.localizedDescription)}
    }
    private func show(_ image:CIImage,angle:Int){
        lastDrawing=timestamp
        let scale=min(1,1080.0/max(image.extent.width,image.extent.height))
        let rotation:CGImagePropertyOrientation=angle==90 ? .right : (angle==180 ? .down : (angle==270 ? .left:.up))
        let p=image.transformed(by:.init(scaleX:scale,y:scale)).oriented(rotation)
        if let img=ci.createCGImage(p,from:p.extent.integral){draw(img)}
    }
    private func depthImage(_ b:CVPixelBuffer,isFront:Bool)->CIImage? {
        guard CVPixelBufferGetPixelFormatType(b)==kCVPixelFormatType_DepthFloat16,CVPixelBufferLockBaseAddress(b,.readOnly)==kCVReturnSuccess else{return nil}
        defer{CVPixelBufferUnlockBaseAddress(b,.readOnly)}
        guard let src=CVPixelBufferGetBaseAddress(b) else{return nil}
        let step=CVPixelBufferGetBytesPerRow(b),w=CVPixelBufferGetWidth(b),h=CVPixelBufferGetHeight(b)
        var px=Data(count:w*h*4)
        let maxZ:Float=isFront ? 1.65:5.5
        px.withUnsafeMutableBytes{(dst:UnsafeMutableRawBufferPointer) in
            let bytes=dst.bindMemory(to:UInt8.self)
            for y in 0..<h {
                let row=src.advanced(by:y*step).assumingMemoryBound(to:Float16.self)
                for x in 0..<w {
                    let z=Float(row[x]),i=4*(y*w+x)
                    let v=z.isFinite && z>0 ? max(0,min(1,1-z/maxZ)):0
                    bytes[i]=UInt8(5+225*v*v);bytes[i+1]=UInt8(10+240*v)
                    bytes[i+2]=UInt8(20+200*v*(1.5-v));bytes[i+3]=255
                }
            }
        }
        return CIImage(bitmapData:px,bytesPerRow:w*4,size:CGSize(width:w,height:h),format:.RGBA8,colorSpace:CGColorSpaceCreateDeviceRGB())
    }
}
