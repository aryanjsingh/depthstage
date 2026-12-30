import AVFoundation
import ARKit
import Foundation
import CoreMotion

extension URL {
    static var store:URL {FileManager.default.urls(for:.documentDirectory,in:.userDomainMask)[0]}
}
struct Probe {
    static let front = AVCaptureDevice.DeviceType.builtInTrueDepthCamera
    static let rear = AVCaptureDevice.DeviceType.builtInLiDARDepthCamera
    static var discovery: AVCaptureDevice.DiscoverySession {
        .init(deviceTypes:[front,rear,.builtInWideAngleCamera,.builtInUltraWideCamera,.builtInTelephotoCamera,.builtInDualCamera,.builtInTripleCamera,.builtInDualWideCamera],mediaType:.video,position:.unspecified)
    }
    static func name(_ d:AVCaptureDevice)->String {
        (d.position == .front ? "front/" : "back/")+d.deviceType.rawValue.replacingOccurrences(of:"AVCaptureDeviceTypeBuiltIn",with:"")
    }
    static func pair(_ s:AVCaptureDevice.DiscoverySession)->Bool {
        s.supportedMultiCamDeviceSets.contains{set in
            set.contains(where:{$0.deviceType == front && $0.position == .front}) && set.contains(where:{$0.deviceType == rear && $0.position == .back})
        }
    }
    static func describe(_ f:AVCaptureDevice.Format)->[String:Any] {
        let size=CMVideoFormatDescriptionGetDimensions(f.formatDescription)
        let four=CMFormatDescriptionGetMediaSubType(f.formatDescription)
        return ["size":[Int(size.width),Int(size.height)],"type":four,"rates":f.videoSupportedFrameRateRanges.map{[$0.minFrameRate,$0.maxFrameRate]}]
    }
    @discardableResult static func scan() -> String {
        let s=discovery
        let m=CMMotionManager()
        var report:[String:Any]=[
            "multiCam":AVCaptureMultiCamSession.isMultiCamSupported,
            "sets":s.supportedMultiCamDeviceSets.map{$0.map{name($0)}.sorted()},
            "pair":pair(s),
            "accelerometer":m.isAccelerometerAvailable,"deviceMotion":m.isDeviceMotionAvailable,
            "gyroscope":m.isGyroAvailable,"magnetometer":m.isMagnetometerAvailable,
            "cameraPermission":AVCaptureDevice.authorizationStatus(for:.video).rawValue,
            "microphonePermission":AVCaptureDevice.authorizationStatus(for:.audio).rawValue,
            "version":Bundle.main.object(forInfoDictionaryKey:"CFBundleVersion") as? String ?? "?",
            "system":ProcessInfo.processInfo.operatingSystemVersionString
        ]
        #if !targetEnvironment(simulator)
        report["faceWorld"]=ARFaceTrackingConfiguration.supportsWorldTracking
        report["sceneDepth"]=ARWorldTrackingConfiguration.supportsFrameSemantics(.sceneDepth)
        #endif
        var options=[String:Any]()
        for d in s.devices where [front,rear,.builtInWideAngleCamera].contains(d.deviceType) {
            options[name(d)] = d.formats.enumerated().map { (i,f)->[String:Any] in
                var item=describe(f)
                item["index"]=i
                item["multiCam"]=f.isMultiCamSupported
                item["depth"]=f.supportedDepthDataFormats.map{describe($0)}
                item["fov"]=f.videoFieldOfView
                return item
            }
        }
        report["formats"]=options
        do {
            let out=try JSONSerialization.data(withJSONObject:report,options:[.prettyPrinted,.sortedKeys])
            try out.write(to:URL.store.appendingPathComponent("Hardware.json"),options:.atomic)
        } catch {return "Can’t save the hardware report. \(error.localizedDescription)"}
        if !AVCaptureMultiCamSession.isMultiCamSupported {return "MultiCam unavailable"}
        return pair(s) ? "Both cameras are listed together" : "Both cameras aren’t listed together"
    }
}
