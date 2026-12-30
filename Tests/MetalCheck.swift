import Foundation
import Metal
import CoreGraphics
import ImageIO
import UniformTypeIdentifiers

@main struct RenderTest {
    static func main() throws {
        let args = CommandLine.arguments
        let a = try DepthArchive(folder:URL(fileURLWithPath:args[1]))
        guard let gpu = MTLCreateSystemDefaultDevice() else { throw DepthReadError("Metal unavailable") }
        let out = URL(fileURLWithPath:args[2])
        let renderer = try ScanRenderer(device:gpu)
        let front = try ScanSurface(index:a.front,side:.front,seconds:3.033,maxDepth:0.70)
        let rear = try ScanSurface(index:a.rear,side:.rear,seconds:3.033,maxDepth:4.2)
        let w=800, h=650
        let color = MTLTextureDescriptor.texture2DDescriptor(pixelFormat:.bgra8Unorm,width:w,height:h,mipmapped:false)
        color.usage = [.renderTarget]; color.storageMode = .shared
        let depth = MTLTextureDescriptor.texture2DDescriptor(pixelFormat:.depth32Float,width:w,height:h,mipmapped:false)
        depth.usage = [.renderTarget]; depth.storageMode = .private
        let pass=MTLRenderPassDescriptor()
        pass.colorAttachments[0].texture=gpu.makeTexture(descriptor:color)
        pass.colorAttachments[0].clearColor=MTLClearColorMake(0.025,0.04,0.06,1)
        pass.colorAttachments[0].loadAction = .clear
        pass.colorAttachments[0].storeAction = .store
        pass.depthAttachment.texture=gpu.makeTexture(descriptor:depth)
        pass.depthAttachment.loadAction = .clear
        pass.depthAttachment.clearDepth=1
        for (i,ss) in [[front],[rear],[front,rear]].enumerated() {
            try renderer.load(ScanPair(surfaces:ss))
            for style in ScanStyle.allCases {
                guard let cmd = renderer.queue.makeCommandBuffer() else { throw DepthReadError("Cannot create command buffer.") }
                var orbit=ScanOrbit()
                if i==2 {orbit.yaw = -1.36}
                renderer.encode(pass,command:cmd,camera:orbit,mode:style)
                cmd.commit()
                cmd.waitUntilCompleted()
                if let error=cmd.error {throw error}
                var pixels=[UInt8](repeating:0,count:w*h*4)
                pass.colorAttachments[0].texture!.getBytes(&pixels,bytesPerRow:w*4,from:MTLRegionMake2D(0,0,w,h),mipmapLevel:0)
                let occupied = stride(from:0,to:pixels.count,by:4).reduce(0){$0+((pixels[$1+1]>30) ? 1 : 0)}
                print(i,style.rawValue,"visible pixels",occupied)
                guard occupied>500 else { throw DepthReadError("The viewer returned an empty frame.") }
                let info = CGBitmapInfo(rawValue:CGImageAlphaInfo.premultipliedFirst.rawValue).union(.byteOrder32Little)
                let provider=CGDataProvider(data:Data(pixels) as CFData)!
                let cg=CGImage(width:w,height:h,bitsPerComponent:8,bitsPerPixel:32,bytesPerRow:w*4,
                               space:CGColorSpaceCreateDeviceRGB(),bitmapInfo:info,provider:provider,decode:nil,
                               shouldInterpolate:true,intent:.defaultIntent)!
                let url=out.appendingPathComponent("view-\(i)-\(style.rawValue).png")
                let target=CGImageDestinationCreateWithURL(url as CFURL,UTType.png.identifier as CFString,1,nil)!
                CGImageDestinationAddImage(target,cg,nil)
                guard CGImageDestinationFinalize(target) else { throw DepthReadError("Could not save preview.") }
            }
        }
    }
}
