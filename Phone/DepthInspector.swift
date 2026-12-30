import SwiftUI
import MetalKit

private enum DepthDisplay: String, CaseIterable, Identifiable {
    case person = "TrueDepth", room = "LiDAR", both = "Both"
    var id:Self { self }
    var initialOrbit: ScanOrbit {
        var v = ScanOrbit()
        if self == .both { v.yaw = -1.33; v.pitch = 0.16; v.zoom = 1.35 }
        return v
    }
}

private struct SampleRequest: Hashable {
    var channel: DepthDisplay
    var frame: Int
    var limit: Float
}

/// Kept off the recorder queue so reading saved geometry can never starve a
/// capture callback. Scrubbing drops requests which are no longer visible.
private actor MeshReader {
    func open(_ folder: URL) throws -> DepthArchive { try DepthArchive(folder:folder) }
    func read(_ archive: DepthArchive, _ request: SampleRequest) throws -> ScanPair {
        let t = archive.times[request.frame]
        var meshes: [ScanSurface] = []
        if request.channel != .room {
            meshes.append(try ScanSurface(index:archive.front,side:.front,seconds:t,maxDepth:request.limit))
        }
        try Task.checkCancellation()
        if request.channel != .person {
            meshes.append(try ScanSurface(index:archive.rear,side:.rear,seconds:t,maxDepth:4.5))
        }
        return ScanPair(surfaces:meshes)
    }
    func share(_ surface: ScanSurface) throws -> URL {
        let dir = FileManager.default.temporaryDirectory.appendingPathComponent("Scan-"+UUID().uuidString,isDirectory:true)
        try FileManager.default.createDirectory(at:dir,withIntermediateDirectories:true)
        let name = String(format:"%@ %.3fs.ply",surface.side.rawValue,surface.seconds)
        let url = dir.appendingPathComponent(name)
        do {
            try surface.ply().write(to:url,options:[.atomic,.completeFileProtection])
            return url
        } catch {
            try? FileManager.default.removeItem(at:dir)
            throw error
        }
    }
}

private struct DepthCanvas: UIViewRepresentable {
    let pair: ScanPair
    let style: ScanStyle
    let orbit: ScanOrbit
    let failure: (String) -> Void

    final class Coordinator: NSObject, MTKViewDelegate {
        var renderer: ScanRenderer?
        var style = ScanStyle.surface
        var camera = ScanOrbit()
        func mtkView(_ view: MTKView, drawableSizeWillChange size: CGSize) { view.setNeedsDisplay() }
        func draw(in view: MTKView) {
            guard let renderer, let pass=view.currentRenderPassDescriptor, let output=view.currentDrawable,
                  let command=renderer.queue.makeCommandBuffer() else { return }
            renderer.encode(pass,command:command,camera:camera,mode:style)
            command.present(output)
            command.commit()
        }
    }
    func makeCoordinator() -> Coordinator { Coordinator() }
    func makeUIView(context: Context) -> MTKView {
        let device = MTLCreateSystemDefaultDevice()
        let view = MTKView(frame:.zero,device:device)
        view.enableSetNeedsDisplay = true
        view.isPaused = true
        view.clearColor = MTLClearColorMake(0.025,0.04,0.06,1)
        view.colorPixelFormat = .bgra8Unorm
        view.depthStencilPixelFormat = .depth32Float
        view.autoResizeDrawable = true
        view.delegate = context.coordinator
        do {
            guard let device else { throw DepthReadError("This view needs a Metal-capable device.") }
            context.coordinator.renderer = try ScanRenderer(device:device)
        } catch { DispatchQueue.main.async { failure(error.localizedDescription) } }
        return view
    }
    func updateUIView(_ view: MTKView, context: Context) {
        let c = context.coordinator
        c.style = style
        c.camera = orbit
        do { try c.renderer?.load(pair) }
        catch { DispatchQueue.main.async { failure(error.localizedDescription) } }
        view.setNeedsDisplay()
    }
}

private struct DepthPackage: Identifiable {
    let url: URL
    let id=UUID()
}

struct DepthInspector: View {
    let dir: URL
    let initialSeconds: Double
    @State private var reader = MeshReader()
    @State private var archive: DepthArchive?
    @State private var pair: ScanPair?
    @State private var channel = DepthDisplay.person
    @State private var style = ScanStyle.surface
    @State private var seconds = 0.0
    @State private var limit: Float = 0.75
    @State private var orbit = ScanOrbit()
    @GestureState private var drag = CGSize.zero
    @GestureState private var pinch: CGFloat = 1
    @State private var error: String?
    @State private var loading = false
    @State private var exporting = false
    @State private var file: DepthPackage?
    @State private var active: SampleRequest?
    @State private var presented: SampleRequest?
    @State private var temporaryFolder: URL?

    private var request: SampleRequest? {
        guard let archive else { return nil }
        let ts = archive.times
        var lo = 0, hi = ts.count
        while lo < hi {
            let mid=(lo+hi)/2
            if ts[mid]<seconds {lo=mid+1} else {hi=mid}
        }
        if lo>0 && (lo == ts.count || (seconds-ts[lo-1])<(ts[lo]-seconds)) {lo-=1}
        return SampleRequest(channel:channel,frame:min(ts.count-1,lo),limit:limit)
    }
    private var displayedOrbit: ScanOrbit {
        ScanOrbit(yaw:orbit.yaw+Float(drag.width)*0.009,
                  pitch:min(1.47,max(-1.47,orbit.pitch+Float(drag.height)*0.009)),
                  zoom:min(4.5,max(0.55,orbit.zoom*Float(pinch))))
    }
    private var dragGesture: some Gesture {
        DragGesture(minimumDistance:2).updating($drag) { v,s,_ in s=v.translation }
            .onEnded { v in
                orbit.yaw += Float(v.translation.width)*0.009
                orbit.pitch = min(1.47,max(-1.47,orbit.pitch+Float(v.translation.height)*0.009))
            }
    }
    private var zoomGesture: some Gesture {
        MagnifyGesture().updating($pinch) { v,s,_ in s=v.magnification }
            .onEnded { v in orbit.zoom = min(4.5,max(0.55,orbit.zoom*Float(v.magnification))) }
    }
    var body: some View {
        GeometryReader { proxy in
            let wide = proxy.size.width > proxy.size.height
            if wide {
                HStack(spacing:0) {
                    canvas
                    ScrollView { controls.padding(16) }.frame(width:min(355,proxy.size.width*0.43))
                }
            } else {
                VStack(spacing:0) {
                    canvas.frame(height:max(175,min(proxy.size.height*0.50,460)))
                    ScrollView { controls.padding(18) }
                }
            }
        }
        .background(Color.graphite)
        .navigationTitle("Depth in 3D")
        .navigationBarTitleDisplayMode(.inline)
        .toolbar {
            ToolbarItem(placement:.topBarTrailing) {
                Button { orbit=channel.initialOrbit } label:{Image(systemName:"arrow.counterclockwise")}
                    .accessibilityLabel("Reset angle and zoom")
            }
        }
        .task { await prepare() }
        .task(id:request) {
            guard let archive, let request else { return }
            await load(archive,request)
        }
        .onChange(of:channel) { _,v in orbit=v.initialOrbit }
        .sheet(item:$file,onDismiss:cleanup) { file in FolderShare(dir:file.url) }
        .onDisappear { if file == nil {cleanup()} }
    }
    @ViewBuilder private var canvas: some View {
        ZStack {
            Color(red:0.025,green:0.04,blue:0.06)
            if let message=error {
                ContentUnavailableView {
                    Label("Couldn’t show this view",systemImage:"exclamationmark.triangle")
                } description:{
                    Text(message)
                } actions:{
                    Button("Try again"){Task{await prepare()}}
                }
            } else if let pair {
                if pair.count > 0 {
                    DepthCanvas(pair:pair,style:style,orbit:displayedOrbit){error=$0}
                        .contentShape(Rectangle())
                        .gesture(dragGesture.simultaneously(with:zoomGesture))
                        .accessibilityElement(children:.ignore)
                        .accessibilityLabel("\(channel.rawValue) \(style.rawValue), \(pair.count) visible samples")
                        .accessibilityAction(named:"Rotate left"){orbit.yaw -= 0.3}
                        .accessibilityAction(named:"Rotate right"){orbit.yaw += 0.3}
                        .accessibilityAction(named:"Zoom in"){orbit.zoom=min(4.5,orbit.zoom*1.25)}
                        .accessibilityAction(named:"Zoom out"){orbit.zoom=max(0.55,orbit.zoom/1.25)}
                } else {
                    ContentUnavailableView("No surface in range",systemImage:"viewfinder",description:Text("Move through the take or raise the front range."))
                }
            } else {
                ProgressView("Reading recorded depth…").tint(.signal)
            }
        }
        .overlay(alignment:.bottom) {
            if let pair, pair.count>0, error == nil {
                HStack {
                    if loading { ProgressView().controlSize(.small) }
                    Text("Drag to rotate · Pinch to zoom")
                }.font(.caption).foregroundStyle(.secondary).padding(.vertical,6).padding(.horizontal,12)
                    .background(.black.opacity(0.73),in:Capsule()).padding(.bottom,10).allowsHitTesting(false)
            }
        }
    }
    @ViewBuilder private var controls:some View {
        if let archive {
            VStack(alignment:.leading,spacing:15) {
                Picker("Sensor",selection:$channel){
                    ForEach(DepthDisplay.allCases){Text($0.rawValue).tag($0)}
                }.pickerStyle(.segmented)
                Picker("View",selection:$style){
                    ForEach(ScanStyle.allCases){Text($0.rawValue).tag($0)}
                }.pickerStyle(.segmented)
                VStack(spacing:1) {
                    HStack {
                        Text("Take position")
                        Spacer()
                        Text(timeText(seconds)+" / "+timeText(archive.duration)).monospacedDigit()
                    }.font(.subheadline)
                    Slider(value:$seconds,in:0...max(archive.duration,0.001),step:1.0/archive.rate)
                        .accessibilityLabel("Take position")
                        .accessibilityValue(timeText(seconds))
                }
                if channel != .room {
                    HStack {
                        Text("Front range").font(.subheadline)
                        Slider(value:$limit,in:0.35...2.5,step:0.05).accessibilityLabel("Front range in metres")
                        Text(String(format:"%.2f m",limit)).monospacedDigit().font(.subheadline)
                    }
                }
                if let pair, presented == request {
                    if pair.surfaces.count == 2 {
                        Label(String(format:"Depth maps %.1f ms apart",pair.separation*1000),systemImage:"clock")
                            .foregroundStyle(pair.separation <= 0.5/archive.rate ? Color.secondary : .orange).font(.footnote)
                        Text("Front and rear share an approximate phone center. Each color shows one sensor’s measured surface.")
                            .font(.footnote).foregroundStyle(.secondary)
                    }
                    ForEach(pair.surfaces,id:\.id) { surface in
                        report(surface,archive:archive)
                    }
                    if pair.surfaces.count == 1, let surface=pair.surfaces.first, surface.triangles>0 {
                        Button {
                            Task { await share(surface) }
                        } label:{
                            Label(exporting ? "Preparing mesh…" : "Share this mesh",systemImage:"square.and.arrow.up")
                                .frame(maxWidth:.infinity,minHeight:34)
                        }.buttonStyle(.bordered).disabled(exporting)
                        Text("Sends only this surface as a PLY file. A face mesh can still identify you.")
                            .font(.footnote).foregroundStyle(.secondary)
                    }
                    Text("Each view uses a single depth map with local smoothing. Open areas had no usable return. Wire shows a coarser grid. Video matches use the nearest map within half a frame.")
                        .font(.footnote).foregroundStyle(.secondary)
                }
            }
        }
    }
    private func report(_ surface: ScanSurface, archive: DepthArchive) -> some View {
        let index=surface.side == .front ? archive.front : archive.rear
        let name=surface.side.rawValue
        return VStack(alignment:.leading,spacing:6) {
            HStack{
                Circle().fill(surface.side == .front ? Color.orange : Color.cyan).frame(width:8,height:8)
                Text(name).font(.subheadline.bold())
                Spacer()
                Text(String(format:"%.3f s",surface.seconds)).foregroundStyle(.secondary)
            }
            LabeledContent("Valid depth",value:String(format:"%.1f%%",surface.coverage*100))
            LabeledContent("In range",value:"\(surface.included) points")
            LabeledContent("Full mesh",value:"\(surface.triangles) triangles")
            LabeledContent("Video matches",value:"\(index.matched) / \(index.totalVideo)")
            LabeledContent("Longest gap",value:String(format:"%.1f ms",index.maxGap*1000))
            if !surface.lensCorrected {
                Text("Lens table unavailable. This view uses a pinhole approximation.").foregroundStyle(.orange)
            }
            if surface.coverage<0.68 {
                Text("Some areas have few returns. Try pointing away from glass or very bright light.").foregroundStyle(.orange)
            }
        }.font(.footnote).monospacedDigit()
    }

    private func prepare() async {
        error=nil
        do {
            let doc=try await reader.open(dir)
            try Task.checkCancellation()
            seconds=max(0,min(doc.duration,initialSeconds))
            archive=doc
            if let r=request, active == r { await load(doc,r) }
        } catch is CancellationError {} catch { self.error=error.localizedDescription }
    }
    private func load(_ archive: DepthArchive,_ req: SampleRequest) async {
        active=req
        loading=true
        defer { if active == req {loading=false} }
        do {
            if pair != nil {try await Task.sleep(nanoseconds:42_000_000)}
            let result=try await reader.read(archive,req)
            try Task.checkCancellation()
            guard req == request else {return}
            self.error=nil
            pair=result
            presented=req
        } catch is CancellationError {} catch { self.error=error.localizedDescription }
    }
    private func share(_ surface: ScanSurface) async {
        exporting=true
        defer {exporting=false}
        do {
            let url=try await reader.share(surface)
            temporaryFolder=url.deletingLastPathComponent()
            file=DepthPackage(url:url)
        } catch {self.error=error.localizedDescription}
    }
    private func cleanup() {
        if let temporaryFolder { try? FileManager.default.removeItem(at:temporaryFolder) }
        temporaryFolder=nil
    }
}
