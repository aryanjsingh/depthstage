import AVFoundation
import CoreVideo

/// Approximate live return coverage, independent of the sample-rate counter.
/// An accurate per-pixel measurement is available in the saved depth viewer.
enum DepthCoverage {
    static func fraction(_ input: AVDepthData) -> Double? {
        let metric = input.depthDataType == kCVPixelFormatType_DepthFloat16 ? input :
            input.converting(toDepthDataType:kCVPixelFormatType_DepthFloat16)
        let buffer = metric.depthDataMap
        guard CVPixelBufferLockBaseAddress(buffer,.readOnly)==kCVReturnSuccess else { return nil }
        defer { CVPixelBufferUnlockBaseAddress(buffer,.readOnly) }
        guard let first = CVPixelBufferGetBaseAddress(buffer) else {return nil}
        let w = CVPixelBufferGetWidth(buffer), h = CVPixelBufferGetHeight(buffer)
        let increment = max(1,max(w,h)/80)
        let bytes = CVPixelBufferGetBytesPerRow(buffer)
        var valid = 0, read = 0
        for y in stride(from:increment/2,to:h,by:increment) {
            let row=first.advanced(by:y*bytes).assumingMemoryBound(to:Float16.self)
            for x in stride(from:increment/2,to:w,by:increment) {
                let z=Float(row[x])
                if z.isFinite && z >= 0.02 && z <= 20 {valid += 1}
                read += 1
            }
        }
        return read == 0 ? nil : Double(valid)/Double(read)
    }
}

extension Live {
    func coverageString(_ key:String) -> String {
        guard let sample=coverage[key], (rates[key] ?? 0) > 0 else {return "—"}
        return String(format:"%.0f%%",sample*100)
    }
    func weak(_ key:String) -> Bool {
        let rate=rates[key] ?? 0
        return (coverage[key] ?? 1) < 0.66 || rate<12
    }
    var depthTip: String? {
        guard ready else {return nil}
        if (coverage["LiDAR"] ?? 1) < 0.66 {
            return "Low LiDAR coverage. Aim the rear camera away from glass or direct sun."
        }
        if (coverage["TrueDepth"] ?? 1) < 0.66 {
            return "Low front depth coverage. Check the lens and step back a little."
        }
        if (rates["LiDAR"] ?? 0) < 12 {return "Rear depth is slow. Hold the phone steady."}
        return nil
    }
}
