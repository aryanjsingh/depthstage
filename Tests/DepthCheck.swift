import Foundation
import simd

@main struct DepthCheck {
    static func main() throws {
        let args = CommandLine.arguments
        guard args.count >= 3 else { throw DepthReadError("Supply a take folder and a destination for test files.") }
        let source = URL(fileURLWithPath:args[1])
        let dest = URL(fileURLWithPath:args[2])
        try FileManager.default.createDirectory(at:dest,withIntermediateDirectories:true)
        let archive = try DepthArchive(folder: source)
        for (sensor,index) in [(DepthSide.front,archive.front),(.rear,archive.rear)] {
            print(sensor.rawValue,index.matched,index.totalVideo,"matched, longest gap",index.maxGap)
            precondition(index.matched <= index.totalVideo && index.matched > 0)
            for t in [0.0,3.033,archive.duration*0.52,archive.duration] {
                let scan = try ScanSurface(index:index,side:sensor,seconds:t,maxDepth:sensor == .front ? 0.75 : 4.2)
                precondition(scan.valid <= scan.width*scan.height && scan.included <= scan.valid)
                precondition(scan.faces.count.isMultiple(of:3))
                for i in scan.faces { precondition(scan.points[Int(i)].w > 0) }
                precondition(scan.center.x.isFinite && scan.radius.isFinite)
                print(String(format:"%.4fs · %.1f%% · %d samples · %d triangles",scan.seconds,100*scan.coverage,scan.included,scan.triangles))
                if t == 3.033 {
                    let ply = try scan.ply()
                    try ply.write(to:dest.appendingPathComponent(sensor.rawValue+".ply"),options:.atomic)
                }
            }
        }
    }
}
