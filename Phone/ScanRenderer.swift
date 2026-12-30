import Foundation
import Metal
import simd

/// No continuous draw loop. A frame is rendered only on scrubbing / orbiting.
/// All depth vertices and faces remain local to this process.
enum ScanStyle: String, CaseIterable, Identifiable {
    case surface = "Surface", points = "Points", wire = "Wire"
    var id: Self { self }
}

struct ScanOrbit {
    var yaw: Float = -0.34
    var pitch: Float = 0.08
    var zoom: Float = 1.17
}

struct ScanPair: Sendable {
    var surfaces: [ScanSurface]
    var count: Int { surfaces.reduce(0) { $0+$1.included } }
    var separation: Double {
        guard surfaces.count == 2 else { return 0 }
        return abs(surfaces[0].seconds-surfaces[1].seconds)
    }
}

final class ScanRenderer {
    private struct Layer {
        let id: UUID
        let vertices: MTLBuffer
        let triangles: MTLBuffer?
        let wire: MTLBuffer?
        let wireCount: Int
        let count, indexCount: Int
        let sensor: DepthSide
        let center: SIMD3<Float>
        let radius: Float
        var validCount: Int
    }

    private struct ViewInfo {
        var model: simd_float4x4
        var perspective: SIMD4<Float>
        var style: SIMD4<Float>
    }
    private let device: MTLDevice
    let queue: MTLCommandQueue
    private let pipeline: MTLRenderPipelineState
    private let depthState: MTLDepthStencilState
    private var layers: [Layer] = []

    init(device: MTLDevice) throws {
        self.device = device
        guard let queue = device.makeCommandQueue() else { throw DepthReadError("The GPU is busy. Try again.") }
        self.queue = queue
        let library = try device.makeLibrary(source: Self.shaders, options: nil)
        let descriptor = MTLRenderPipelineDescriptor()
        descriptor.vertexFunction = library.makeFunction(name:"surfaceVS")
        descriptor.fragmentFunction = library.makeFunction(name:"surfaceFS")
        descriptor.colorAttachments[0].pixelFormat = .bgra8Unorm
        descriptor.depthAttachmentPixelFormat = .depth32Float
        pipeline = try device.makeRenderPipelineState(descriptor:descriptor)
        let depth = MTLDepthStencilDescriptor()
        depth.isDepthWriteEnabled = true
        depth.depthCompareFunction = .lessEqual
        guard let d = device.makeDepthStencilState(descriptor:depth) else {
            throw DepthReadError("Could not initialize depth drawing.")
        }
        self.depthState = d
    }

    private func buffer<T>(_ values: [T]) -> MTLBuffer? {
        guard !values.isEmpty else { return nil }
        return values.withUnsafeBytes { bytes in
            guard let p = bytes.baseAddress else { return nil }
            return device.makeBuffer(bytes:p,length:bytes.count,options:.storageModeShared)
        }
    }
    func load(_ pair: ScanPair) throws {
        if pair.surfaces.map(\.id) == layers.map(\.id) { return }
        var next: [Layer] = []
        for surface in pair.surfaces {
            guard let vertices = buffer(surface.points) else { throw DepthReadError("Could not load these depth samples.") }
            let ids = buffer(surface.faces)
            if ids == nil && !surface.faces.isEmpty { throw DepthReadError("Could not load this mesh.") }
            next.append(Layer(id:surface.id,vertices:vertices,triangles:ids,wire:buffer(surface.previewWire),wireCount:surface.previewWire.count,count:surface.points.count,
                              indexCount:surface.faces.count,sensor:surface.side,center:surface.center,
                              radius:surface.radius,validCount:surface.included))
        }
        layers = next
    }
    private func model(_ camera: ScanOrbit, center: SIMD3<Float>) -> simd_float4x4 {
        let yaw = simd_quatf(angle:camera.yaw,axis:SIMD3(0,1,0))
        let pitch = simd_quatf(angle:camera.pitch,axis:SIMD3(1,0,0))
        var basis = simd_float4x4(pitch*yaw)
        basis.columns.3 = SIMD4((pitch*yaw).act(-center),1)
        return basis
    }
    func encode(_ pass: MTLRenderPassDescriptor, command: MTLCommandBuffer, camera: ScanOrbit, mode: ScanStyle) {
        guard let texture = pass.colorAttachments[0].texture,
              let encoder = command.makeRenderCommandEncoder(descriptor:pass) else { return }
        defer { encoder.endEncoding() }
        encoder.setRenderPipelineState(pipeline)
        encoder.setDepthStencilState(depthState)
        encoder.setCullMode(.none)
        let aspect = Float(texture.width)/Float(max(1,texture.height))
        let two = layers.count == 2
        guard let first = layers.first else { return }
        var center = first.center, radius = first.radius
        if two, let last = layers.last {
            let second = last.center*SIMD3(-1,1,-1)
            center = 0.5*(first.center+second)
            radius = max(first.radius,last.radius)+0.45*simd_distance(first.center,second)
        }
        let distance = 2.13*max(0.06,radius)/max(0.25,camera.zoom)
        let focal: Float = 2.20*min(1,aspect)
        var view = ViewInfo(model:model(camera,center:center),perspective:SIMD4(focal/aspect,focal,distance,0.008),
                             style:SIMD4(1,0,0,0))
        encoder.setTriangleFillMode(mode == .wire ? .lines : .fill)
        for layer in layers where layer.validCount > 0 {
            let reverse: Float = two && layer.sensor == .rear ? -1 : 1
            view.style = SIMD4(reverse,layer.sensor == .rear ? 1:0,mode == .points ? 1:0,mode == .wire ? 1:0)
            encoder.setVertexBytes(&view,length:MemoryLayout<ViewInfo>.stride,index:1)
            encoder.setVertexBuffer(layer.vertices,offset:0,index:0)
            if mode != .points, let ids = mode == .wire ? layer.wire : layer.triangles {
                encoder.drawIndexedPrimitives(type:.triangle,indexCount:mode == .wire ? layer.wireCount : layer.indexCount,
                                              indexType:.uint32,indexBuffer:ids,indexBufferOffset:0)
            } else {
                view.style.z = 1
                encoder.setVertexBytes(&view,length:MemoryLayout<ViewInfo>.stride,index:1)
                encoder.drawPrimitives(type:.point,vertexStart:0,vertexCount:layer.count)
            }
        }
    }

    // Built from this fixed source by the system Metal compiler. No downloaded
    // code or external shader tools are required on the capture device.
    private static let shaders = """
    #include <metal_stdlib>
    using namespace metal;
    struct View { float4x4 model; float4 projection; float4 style; };
    struct Varying {
        float4 p [[position]];
        float3 eye;
        float3 rgb;
        float2 flags [[flat]];
        float size [[point_size]];
    };
    vertex Varying surfaceVS(uint i [[vertex_id]], device const float4 *points [[buffer(0)]],
                             constant View &view [[buffer(1)]]) {
        float4 point = points[i];
        float3 local = point.xyz*float3(view.style.x,1,view.style.x);
        float3 eye = (view.model*float4(local,1)).xyz;
        float d = view.projection.z-eye.z;
        float4 clip = float4(eye.xy*view.projection.xy,d-view.projection.w,d);
        float3 front = mix(float3(1.0,0.82,0.59),float3(0.50,0.80,0.75),smoothstep(0.16,0.78,point.w));
        float3 rear = mix(float3(0.64,0.91,1.0),float3(0.17,0.46,0.65),smoothstep(0.25,4.0,point.w));
        Varying v;
        v.p = point.w>0.0 ? clip : float4(-4,-4,-1,1);
        v.eye = eye;
        v.rgb = mix(front,rear,view.style.y);
        v.flags = view.style.zw;
        v.size = mix(1.05,1.55,view.style.y);
        return v;
    }
    fragment float4 surfaceFS(Varying v [[stage_in]]) {
        if (v.flags.x+v.flags.y > 0.5) return float4(v.rgb,1);
        float3 normal = normalize(cross(dfdx(v.eye),dfdy(v.eye)));
        if (normal.z<0) normal=-normal;
        float key = saturate(dot(normal,normalize(float3(-.44,.64,.7))));
        float edge = saturate(dot(normal,normalize(float3(.95,.18,-.23))));
        return float4(v.rgb*(.37+.58*key+.15*normal.z+.33*edge*edge),1);
    }
    """
}
