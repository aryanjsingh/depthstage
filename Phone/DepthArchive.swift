import Foundation
import simd

/// This reader is shared by the phone and the desktop validation harness.
/// Keep hardware time separate from timestamps embedded in the video tracks.
enum DepthSide: String, CaseIterable, Sendable {
    case front = "TrueDepth"
    case rear = "LiDAR"
}

struct DepthReadError: LocalizedError {
    let detail: String
    init(_ detail: String) { self.detail = detail }
    var errorDescription: String? { detail }
}

struct ScanIntrinsics: Sendable {
    let center: SIMD2<Float>
    let referenceSize: SIMD2<Float>
    let table: [Float]
    var rectified: Bool { !table.isEmpty }
    init(_ entry: [String: Any]?) throws {
        guard let entry else {
            center = .zero
            referenceSize = .one
            table = []
            return
        }
        guard let size = entry["size"] as? [NSNumber], size.count == 2,
              size[0].floatValue > 0, size[1].floatValue > 0,
              let c = entry["center"] as? [NSNumber], c.count == 2 else {
            throw DepthReadError("Invalid calibration dimensions.")
        }
        center = SIMD2(c[0].floatValue,c[1].floatValue)
        referenceSize = SIMD2(size[0].floatValue,size[1].floatValue)
        // Distorted sample centres -> rectilinear points. Apple's forward
        // table is for resampling an entire image in the other direction.
        if let encoded = entry["inverseDistortion"] as? String {
            guard let bytes = Data(base64Encoded: encoded), bytes.count >= 8,
                  bytes.count <= 4096, bytes.count.isMultiple(of: 4) else {
                throw DepthReadError("Damaged depth calibration table.")
            }
            table = bytes.withUnsafeBytes { ptr -> [Float] in
                stride(from: 0, to: ptr.count, by: 4).map {
                    Float(bitPattern: UInt32(littleEndian: ptr.loadUnaligned(fromByteOffset: $0, as: UInt32.self)))
                }
            }
            guard table.allSatisfy({ $0.isFinite && abs($0) < 0.5 }) else {
                throw DepthReadError("Invalid lens calibration values.")
            }
        } else { table = [] }
    }

    func rays(width: Int, height: Int, camera: SIMD4<Float>, angle: Int) -> [SIMD2<Float>] {
        let dimensions = SIMD2(Float(width), Float(height))
        let scale = referenceSize / dimensions
        let farCorner = simd_max(center, referenceSize - center)
        let step = Float(max(0, table.count-1)) / max(0.0001, simd_length(farCorner))
        let pp = SIMD2(camera.z, camera.w), focal = SIMD2(camera.x, camera.y)
        var result = [SIMD2<Float>](repeating: .zero, count: width*height)
        for y in 0..<height {
            for x in 0..<width {
                var pix = SIMD2(Float(x)+0.5, Float(y)+0.5)
                if !table.isEmpty {
                    let delta = pix*scale-center
                    let r = min(Float(table.count-1),simd_length(delta)*step)
                    let lo = Int(r), hi = min(lo+1,table.count-1)
                    let magnification = table[lo]+(table[hi]-table[lo])*(r-Float(lo))
                    pix += delta * magnification / scale
                }
                let v = (pix-pp) / focal
                let uv: SIMD2<Float>
                switch angle {
                case 90: uv = SIMD2(-v.y,-v.x)
                case 180: uv = SIMD2(-v.x,v.y)
                case 270: uv = SIMD2(v.y,v.x)
                default: uv = SIMD2(v.x,-v.y)
                }
                result[y*width+x] = uv
            }
        }
        return result
    }
}

struct ArchiveEntry: Sendable {
    var time: Double
    var offset: UInt64
    var width: Int
    var height: Int
    var camera: SIMD4<Float>
}

struct DepthIndex: Sendable {
    var entries: [ArchiveEntry]
    var calibration: ScanIntrinsics
    var rotation: Int
    var source: URL
    var matched = 0
    var totalVideo = 0
    var maxGap: Double = 0

    func nearest(_ t: Double) -> Int {
        var lo = 0, hi = entries.count
        while lo < hi {
            let i = (lo + hi) / 2
            if entries[i].time < t { lo = i + 1 } else { hi = i }
        }
        if lo <= 0 { return 0 }
        if lo == entries.count { return lo - 1 }
        return t - entries[lo-1].time < entries[lo].time - t ? lo-1 : lo
    }

    func read(_ index: Int) throws -> (ArchiveEntry, Data) {
        guard entries.indices.contains(index) else { throw DepthReadError("Depth frame unavailable.") }
        let info = entries[index]
        let expected = info.width * info.height * 2
        let handle = try FileHandle(forReadingFrom: source)
        defer { try? handle.close() }
        try handle.seek(toOffset: info.offset)
        guard let bytes = try handle.read(upToCount: expected), bytes.count == expected else {
            throw DepthReadError("The depth map ends unexpectedly. Check the original take.")
        }
        return (info, bytes)
    }
}

struct DepthArchive: Sendable {
    let front: DepthIndex
    let rear: DepthIndex
    let times: [Double]
    let rate: Double
    var duration: Double { max(0, times.last ?? 0) }

    private struct Event: Decodable {
        let kind: String
        let t: Double
        let w, h: Int?
        let K: [Float]?
        let offset: UInt64?
    }

    init(folder: URL) throws {
        let summary = try Data(contentsOf: folder.appendingPathComponent("take.json"))
        guard let meta = try JSONSerialization.jsonObject(with: summary) as? [String:Any],
              ["DepthStage/1","RoomTake/1"].contains(meta["format"] as? String ?? ""),
              let t0 = (meta["t0"] as? NSNumber)?.doubleValue else {
            throw DepthReadError("An indexed DepthStage recording is required.")
        }
        let fps = (meta["targetFPS"] as? NSNumber)?.doubleValue ?? 30
        guard fps.isFinite, fps > 0, fps <= 240 else { throw DepthReadError("Invalid camera rate.") }
        let decoder = JSONDecoder()
        var maps = [String: [ArchiveEntry]]()
        var videos = [String: [Double]]()
        var offsets: [String: UInt64] = [:]
        let file = try FileHandle(forReadingFrom: folder.appendingPathComponent("events.jsonl"))
        defer { try? file.close() }
        var carry = Data()
        func parse(_ raw: Data.SubSequence) throws {
            guard !raw.isEmpty else { return }
            let e = try decoder.decode(Event.self, from: raw)
            if e.kind == "front" || e.kind == "rear" {
                videos[e.kind,default: []].append(e.t - t0)
                return
            }
            guard DepthSide(rawValue: e.kind) != nil else { return }
            guard let w = e.w, let h = e.h, (2...4096).contains(w), (2...4096).contains(h), w*h <= 2_100_000,
                  let offset = e.offset, offset == offsets[e.kind,default: 0],
                  e.t - t0 > (maps[e.kind]?.last?.time ?? -.infinity) else {
                throw DepthReadError("Incomplete calibration or depth index for \(e.kind).")
            }
            let cam: SIMD4<Float>
            if let k = e.K, k.count == 4, k.allSatisfy({$0.isFinite}), k[0] > 1, k[1] > 1 {
                cam = SIMD4(k[0], k[1], k[2], k[3])
            } else if let prev = maps[e.kind]?.last?.camera {
                cam = prev
            } else {
                let sideKey = e.kind == "TrueDepth" ? "front" : "rear"
                let fov = ((meta[sideKey] as? [String: Any])?["fov"] as? NSNumber)?.doubleValue ?? 70.0
                let f = Float(Double(w) / (2.0 * tan(fov * .pi / 360.0)))
                cam = SIMD4(f, f, Float(w) * 0.5, Float(h) * 0.5)
            }
            offsets[e.kind] = offset + UInt64(w*h*2)
            maps[e.kind,default: []].append(ArchiveEntry(time:e.t-t0,offset:offset,width:w,height:h,
                                                         camera:cam))
        }
        while let data = try file.read(upToCount: 256*1024), !data.isEmpty {
            try Task.checkCancellation()
            carry.append(data)
            var start = carry.startIndex
            for i in carry.indices where carry[i] == 10 {
                try parse(carry[start..<i])
                start = i+1
            }
            carry = Data(carry[start...])
            if carry.count > 524288 { throw DepthReadError("The take index is damaged.") }
        }
        if !carry.isEmpty { try parse(carry) }

        func build(_ side: DepthSide, _ channel: String) throws -> DepthIndex {
            let key = side.rawValue
            guard let entries = maps[key], !entries.isEmpty, let ts = videos[channel], !ts.isEmpty,
                  let details = meta[channel] as? [String: Any], let angle = details["rotateCW"] as? Int,
                  [0,90,180,270].contains(angle) else {
                throw DepthReadError("Missing \(key) frames. The original video is still available.")
            }
            let url = folder.appendingPathComponent(key+".f16")
            let size = try url.resourceValues(forKeys:[.fileSizeKey]).fileSize
            guard let size, UInt64(size) == offsets[key] else {
                throw DepthReadError("The \(key) data is incomplete.")
            }
            var index = DepthIndex(entries:entries,
                                   calibration:try ScanIntrinsics(meta[key+"Calibration"] as? [String:Any]),
                                   rotation:angle,source:url)
            index.totalVideo = ts.count
            for t in ts where abs(entries[index.nearest(t)].time-t) <= 0.5/fps {
                index.matched += 1
            }
            for j in 1..<entries.count {
                index.maxGap = max(index.maxGap, entries[j].time-entries[j-1].time)
            }
            return index
        }
        front = try build(.front,"front")
        rear = try build(.rear,"rear")
        times = videos["front"] ?? []
        rate = fps
    }
}

struct ScanSurface: Sendable {
    /// xy in the oriented image, +Y up, -Z toward the scene. w is range
    /// on the optical axis. Zero is an invalid vertex, never a return.
    var points: [SIMD4<Float>]
    var faces: [UInt32]
    var previewWire: [UInt32]
    var width: Int
    var height: Int
    var side: DepthSide
    var seconds: Double
    var valid: Int
    var included: Int
    var center: SIMD3<Float>
    var radius: Float
    var lensCorrected: Bool
    var id = UUID()
    var coverage: Double { Double(valid) / Double(max(1,width*height)) }
    var triangles: Int { faces.count / 3 }

    init(index: DepthIndex, side: DepthSide, seconds: Double, maxDepth: Float) throws {
        let (entry, bytes) = try index.read(index.nearest(seconds))
        let w = entry.width, h = entry.height
        let rays = index.calibration.rays(width:w,height:h,camera:entry.camera,angle:index.rotation)
        var values = [SIMD4<Float>](repeating: .zero, count: w*h)
        var low = SIMD3<Float>(repeating: .infinity)
        var high = SIMD3<Float>(repeating: -.infinity)
        var total = 0, clipped = 0
        bytes.withUnsafeBytes { buffer in
            let depths = buffer.bindMemory(to: UInt16.self)
            for i in 0..<w*h {
                let d = Float(Float16(bitPattern:UInt16(littleEndian:depths[i])))
                guard d.isFinite, d >= 0.02, d <= 20 else { continue }
                total += 1
                guard d > (side == .front ? 0.10 : 0.20), d <= maxDepth else { continue }
                let q = SIMD3(rays[i].x*d,rays[i].y*d,-d)
                values[i] = SIMD4(q,d)
                low = simd_min(low,q)
                high = simd_max(high,q)
                clipped += 1
            }
        }
        try Task.checkCancellation()
        // Denoise within the same surface. Never fill a missing return.
        // Successive, increasingly wide taps smooth quantisation steps at
        // a fraction of the cost of a full 2-D bilateral kernel.
        let native = values
        if w >= 16 && h >= 16 {
            var src = values.map(\.w)
            var dst = src
            for radius in (side == .front ? [1,1,2,2,3,3] : [1,1,2]) {
                try Task.checkCancellation()
                for y in radius..<h-radius {
                    for x in radius..<w-radius {
                        let i = y*w+x
                        let z = src[i]
                        if z <= 0 { continue }
                        let sigma = (side == .front ? 0.006 : 0.012) + 0.011*z
                        var d = z*1.4, mass: Float = 1.4
                        for tap in 0..<4 {
                            let offset = tap < 2 ? radius : w*radius
                            let j = i + (tap.isMultiple(of:2) ? offset : -offset)
                            let other = src[j]
                            let u = (other-z)/sigma
                            if other <= 0 || abs(u)>2.4 {continue}
                            let weight = 1/(1+u*u*u*u)
                            d += other*weight
                            mass += weight
                        }
                        dst[i] = d/mass
                    }
                }
                swap(&src,&dst)
            }
            for i in 0..<w*h where src[i]>0 {
                let z = src[i]
                values[i] = SIMD4(rays[i].x*z,rays[i].y*z,-z,z)
            }
        }
        var ids = [UInt32]()
        ids.reserveCapacity(max(0,(w-1)*(h-1)*6))
        let jump: Float = side == .front ? 0.0035 : 0.022
        let ratio: Float = side == .front ? 0.019 : 0.035
        @inline(__always) func add(_ a: Int, _ b: Int, _ c: Int) {
            let first = native[a].w, second = native[b].w, third = native[c].w
            let z = min(first,second,third)
            guard z > 0, max(first,second,third)-z < jump + ratio*z else { return }
            ids.append(UInt32(a)); ids.append(UInt32(b)); ids.append(UInt32(c))
        }
        @inline(__always) func gap(_ a: Int, _ b: Int) -> Float {
            let x = native[a].w, y = native[b].w
            return min(x,y) > 0 ? abs(x-y) : .infinity
        }
        for y in 0..<h-1 {
            for x in 0..<w-1 {
                let a = y*w+x, b = a+1, c = a+w, d = c+1
                if gap(a,d) <= gap(b,c) { add(a,d,b); add(a,c,d) }
                else { add(a,c,b); add(b,c,d) }
            }
        }
        // A sparse wire preview remains legible at phone size. The
        // downloadable PLY always contains the full validated face list.
        var wire = [UInt32]()
        let step = max(2, w/73)
        for y in stride(from:0, to:max(0,h-step), by:step) {
            for x in stride(from:0, to:max(0,w-step), by:step) {
                let a = y*w+x, b = a+step, c = a+w*step, d = c+step
                var validSquare = true
                for v in 0...step {
                    for u in 0...step {
                        let j = a+v*w+u
                        let z = native[j].w
                        if z <= 0 || (u>0 && gap(j-1,j)>jump+ratio*z) || (v>0 && gap(j-w,j)>jump+ratio*z) {
                            validSquare = false
                            break
                        }
                    }
                    if !validSquare {break}
                }
                if validSquare {wire.append(contentsOf:[UInt32(a),UInt32(d),UInt32(b),UInt32(a),UInt32(c),UInt32(d)])}
            }
        }
        self.previewWire = wire
        self.points = values
        self.faces = ids
        self.width = w
        self.height = h
        self.side = side
        self.seconds = entry.time
        self.valid = total
        self.included = clipped
        self.center = clipped > 0 ? (low+high)*0.5 : .zero
        self.radius = clipped > 0 ? max(0.08,simd_length(high-low)*0.5) : 0.2
        self.lensCorrected = index.calibration.rectified
    }

    /// A portable binary mesh. Strip unused vertices and all capture metadata.
    func ply() throws -> Data {
        guard triangles > 0 else { throw DepthReadError("There is no connected surface at this time.") }
        var map = [UInt32](repeating: .max, count: points.count)
        var positions: [Float] = []
        var compact = faces
        for j in faces.indices {
            let i = Int(faces[j])
            if map[i] == UInt32.max {
                let v = points[i]
                map[i] = UInt32(positions.count/3)
                positions.append(v.x); positions.append(v.y); positions.append(v.z)
            }
            compact[j] = map[i]
        }
        var data = Data("""
        ply
        format binary_little_endian 1.0
        comment DepthStage visible surface in metres, Y up
        element vertex \(positions.count/3)
        property float x
        property float y
        property float z
        element face \(triangles)
        property list uchar int vertex_indices
        end_header

        """.utf8)
        data.reserveCapacity(data.count + positions.count*4 + triangles*13)
        positions.withUnsafeBytes { data.append(contentsOf:$0) }
        compact.withUnsafeBytes { bytes in
            for i in 0..<triangles {
                data.append(3)
                data.append(contentsOf:bytes[i*12..<i*12+12])
            }
        }
        return data
    }
}
