import Foundation
import AVFoundation
import CoreMedia
import simd

struct RigError: LocalizedError {
    let message:String
    init(_ value:String){message=value}
    var errorDescription:String? {message}
}
func matrix34(_ m:simd_float4x3)->[Float] {
    var a=[Float]()
    for row in 0..<3 {for col in 0..<4 {a.append(m[col][row])}}
    return a
}
func matrix33(_ m:simd_float3x3)->[Float] {
    [m[0][0],m[1][1],m[2][0],m[2][1]]
}
func matrixFromVideo(_ sample:CMSampleBuffer)->[Float]? {
    guard let data = CMGetAttachment(sample,key:kCMSampleBufferAttachmentKey_CameraIntrinsicMatrix,attachmentModeOut:nil) as? Data,
          data.count >= MemoryLayout<simd_float3x3>.size else {return nil}
    return data.withUnsafeBytes {matrix33($0.loadUnaligned(as:simd_float3x3.self))}
}
extension AVCaptureDevice.Format {
    var dims:CMVideoDimensions {CMVideoFormatDescriptionGetDimensions(formatDescription)}
    func allows(_ fps:Int)->Bool {
        videoSupportedFrameRateRanges.contains{$0.minFrameRate<=Double(fps) && $0.maxFrameRate>=Double(fps)}
    }
    var subtype:FourCharCode {CMFormatDescriptionGetMediaSubType(formatDescription)}
}

struct Choice {
    let front:Int, rear:Int, depth:Int, fps:Int
    var label:String { "\(front) + \(rear), depth \(depth), \(fps) fps" }
    static func list(high:Bool)->[Choice] {
        var a=[Choice]()
        if high {
            a.append(Choice(front:3840,rear:1280,depth:320,fps:30))
            a.append(Choice(front:3840,rear:640,depth:320,fps:30))
        }
        a += [Choice(front:1920,rear:1280,depth:640,fps:30),
              Choice(front:1920,rear:640,depth:640,fps:30),
              Choice(front:1920,rear:640,depth:320,fps:30),
              Choice(front:1280,rear:640,depth:320,fps:30),
              Choice(front:1280,rear:640,depth:320,fps:24)]
        return a
    }
}

/// One RGB and one depth stream from the same physical direction.
/// No automatic mirroring, stabilization, or rotation can separate RGB from depth.
final class CameraPair {
    let camera:AVCaptureDevice
    let input:AVCaptureDeviceInput
    let video=AVCaptureVideoDataOutput()
    let depth=AVCaptureDepthDataOutput()
    let rotation:AVCaptureDevice.RotationCoordinator
    let isFront:Bool
    let rgbName:String
    let depthName:String
    var sync:AVCaptureDataOutputSynchronizer!
    var captureAngle:Int {
        let degrees=rotation.videoRotationAngleForHorizonLevelCapture
        guard degrees.isFinite else {return 0}
        return (Int(round(degrees/90))*90+360) % 360
    }
    var dims:CMVideoDimensions {camera.activeFormat.dims}
    var info:[String:Any] {
        let f=camera.activeFormat
        var d:[String:Any]=["lens":Probe.name(camera),"width":Int(dims.width),"height":Int(dims.height),"fov":f.videoFieldOfView,"rotateCW":captureAngle,"mirrored":false]
        if let a=camera.activeDepthDataFormat {
            d["depthWidth"]=Int(a.dims.width)
            d["depthHeight"]=Int(a.dims.height)
        }
        return d
    }
    static func select(_ d:AVCaptureDevice,width:Int,depthWidth:Int,fps:Int) throws -> (AVCaptureDevice.Format,AVCaptureDevice.Format) {
        let candidates=d.formats.filter{ f in
            f.dims.width==Int32(width) && f.isMultiCamSupported && f.allows(fps) &&
            [kCVPixelFormatType_420YpCbCr8BiPlanarVideoRange,kCVPixelFormatType_420YpCbCr8BiPlanarFullRange].contains(f.subtype)
        }.sorted { a,b in
            func score(_ f:AVCaptureDevice.Format)->Int {
                let maxRate=f.videoSupportedFrameRateRanges.map{$0.maxFrameRate}.max() ?? 120
                return Int(maxRate)*2 + (f.subtype==kCVPixelFormatType_420YpCbCr8BiPlanarVideoRange ? 0 : 1)
            }
            return score(a)<score(b)
        }
        for f in candidates {
            let choices=f.supportedDepthDataFormats.filter {df in df.dims.width == Int32(depthWidth) && df.allows(fps) }
            for typ in [kCVPixelFormatType_DepthFloat16,kCVPixelFormatType_DepthFloat32] {
                if let df=choices.first(where:{$0.subtype==typ}) {return(f,df)}
            }
        }
        throw RigError("No matching depth format for \(Probe.name(d)) at \(width) pixels.")
    }
    init(session:AVCaptureMultiCamSession,device:AVCaptureDevice,choice:Choice,crispShutter:Bool) throws {
        camera=device
        isFront = device.position == .front
        rgbName=isFront ? "front":"rear"
        depthName=isFront ? "TrueDepth":"LiDAR"
        let (rgb,df)=try Self.select(device,width:isFront ? choice.front:choice.rear,depthWidth:isFront ? choice.depth:320,fps:choice.fps)
        input=try AVCaptureDeviceInput(device:device)
        rotation=AVCaptureDevice.RotationCoordinator(device:device,previewLayer:nil)
        let dur=CMTime(value:1,timescale:CMTimeScale(choice.fps))
        try camera.lockForConfiguration()
        do {
            defer {camera.unlockForConfiguration()}
            camera.activeFormat=rgb
            camera.activeDepthDataFormat=df
            camera.activeVideoMinFrameDuration=dur
            camera.activeVideoMaxFrameDuration=dur
            camera.activeDepthDataMinFrameDuration=dur
            if camera.isFocusModeSupported(.continuousAutoFocus){camera.focusMode = .continuousAutoFocus}
            if camera.isExposureModeSupported(.continuousAutoExposure){camera.exposureMode = .continuousAutoExposure}
            if camera.isWhiteBalanceModeSupported(.continuousAutoWhiteBalance){camera.whiteBalanceMode = .continuousAutoWhiteBalance}
            // Cap shutter at 180-degree cinema rule (1/(2*fps), e.g. 1/60s at 30fps) so fast turns
            // and hand gestures stay sharp for hair matting and rear LiDAR optical flow.
            if crispShutter {
                let cap=CMTime(value:1,timescale:CMTimeScale(choice.fps*2))
                if CMTimeCompare(cap,rgb.minExposureDuration) >= 0 && CMTimeCompare(cap,rgb.maxExposureDuration) <= 0 {
                    camera.activeMaxExposureDuration=cap
                }
            } else {
                camera.activeMaxExposureDuration = .invalid
            }
        }
        guard session.canAddInput(input) else {throw RigError("The \(depthName) input cannot share this session.")}
        session.addInputWithNoConnections(input)
        input.videoMinFrameDurationOverride=dur
        video.alwaysDiscardsLateVideoFrames=true
        video.automaticallyConfiguresOutputBufferDimensions=false
        video.deliversPreviewSizedOutputBuffers=false
        depth.alwaysDiscardsLateDepthData=true
        depth.isFilteringEnabled=false
        for (kind,out) in [(AVMediaType.video, video as AVCaptureOutput),(.depthData,depth as AVCaptureOutput)] {
            guard let port=input.ports.first(where:{$0.mediaType==kind}) else {throw RigError("Missing \(kind.rawValue) port on \(depthName).")}
            guard session.canAddOutput(out) else {throw RigError("Cannot attach \(depthName) \(kind.rawValue).")}
            session.addOutputWithNoConnections(out)
            let connection=AVCaptureConnection(inputPorts:[port],output:out)
            guard session.canAddConnection(connection) else {throw RigError("The \(depthName) \(kind.rawValue) connection was refused.")}
            session.addConnection(connection)
            if connection.isVideoMirroringSupported {
                connection.automaticallyAdjustsVideoMirroring=false
                connection.isVideoMirrored=false
            }
            if connection.isVideoRotationAngleSupported(0) {connection.videoRotationAngle=0}
            if kind == .video {
                if connection.isVideoStabilizationSupported {connection.preferredVideoStabilizationMode = .off}
                if connection.isCameraIntrinsicMatrixDeliverySupported {connection.isCameraIntrinsicMatrixDeliveryEnabled=true}
                if video.availableVideoPixelFormatTypes.contains(rgb.subtype) {
                    video.videoSettings=[kCVPixelBufferPixelFormatTypeKey as String:rgb.subtype]
                }
            }
        }
        sync=AVCaptureDataOutputSynchronizer(dataOutputs:[video,depth])
    }
}

final class CaptureRig {
    let session=AVCaptureMultiCamSession()
    let front:CameraPair
    let rear:CameraPair
    var microphone:AVCaptureAudioDataOutput?
    let choice:Choice
    var warnings=[String]()
    var info:[String:Any] {
        var a:[String:Any]=["front":front.info,"rear":rear.info,"targetFPS":choice.fps,"hardwareCost":session.hardwareCost,
                            "pressureCost":session.systemPressureCost,"audio":microphone != nil,"warnings":warnings]
        // Calibration is optional. Never manufacture a factory baseline.
        let a0=rear.camera.constituentDevices.first(where:{$0.deviceType == .builtInWideAngleCamera}) ?? rear.camera
        let b0=front.camera.constituentDevices.first(where:{$0.deviceType == .builtInWideAngleCamera}) ?? front.camera
        if let ext=AVCaptureDevice.extrinsicMatrix(from:a0,to:b0),ext.count>=MemoryLayout<simd_float4x3>.size {
            a["rearToFrontMM"]=ext.withUnsafeBytes {matrix34($0.loadUnaligned(as:simd_float4x3.self))}
        }
        return a
    }
    init(_ candidate:Choice,sound:Bool,crispShutter:Bool=true) throws {
        self.choice=candidate
        let disc=Probe.discovery
        guard Probe.pair(disc),
              let camA=disc.devices.first(where:{$0.deviceType==Probe.front && $0.position == .front}),
              let camB=disc.devices.first(where:{$0.deviceType==Probe.rear && $0.position == .back}) else {
            throw RigError("This iPhone does not offer TrueDepth and LiDAR together.")
        }
        let s=session
        s.beginConfiguration()
        s.automaticallyConfiguresCaptureDeviceForWideColor=false
        do {
            front=try CameraPair(session:s,device:camA,choice:candidate,crispShutter:crispShutter)
            rear=try CameraPair(session:s,device:camB,choice:candidate,crispShutter:crispShutter)
            if sound,let mic=AVCaptureDevice.default(for:.audio) {
                let input=try AVCaptureDeviceInput(device:mic)
                let output=AVCaptureAudioDataOutput()
                if s.canAddInput(input) {
                    s.addInputWithNoConnections(input)
                    if s.canAddOutput(output),let port=input.ports.first(where:{$0.mediaType == .audio}) {
                        s.addOutputWithNoConnections(output)
                        let link=AVCaptureConnection(inputPorts:[port],output:output)
                        if s.canAddConnection(link) {s.addConnection(link);microphone=output}
                    }
                }
            }
        } catch {s.commitConfiguration();throw error}
        s.commitConfiguration()
        guard s.hardwareCost <= 1.0001 else {throw RigError("Over hardware budget (\(Int(s.hardwareCost*100))%).")}
        guard front.camera.activeDepthDataFormat != nil && rear.camera.activeDepthDataFormat != nil else {throw RigError("The phone disabled a depth output.")}
        if sound && microphone==nil {warnings.append("Microphone unavailable. This take will be silent.")}
    }
    func host(_ pts:CMTime)->Double {
        guard let clock=session.synchronizationClock else {return pts.seconds}
        return CMSyncConvertTime(pts,from:clock,to:CMClockGetHostTimeClock()).seconds
    }
    func close() {
        front.sync.setDelegate(nil,queue:nil)
        rear.sync.setDelegate(nil,queue:nil)
        microphone?.setSampleBufferDelegate(nil,queue:nil)
        if session.isRunning {session.stopRunning()}
    }
}
