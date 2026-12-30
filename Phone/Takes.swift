import SwiftUI
import AVKit
struct Details:View {
    @Environment(\.dismiss) var dismiss
    @ObservedObject var desk:Desk
    var body:some View {
        NavigationStack {
            List {
                Section("Cameras"){
                    Text(desk.report)
                    if desk.live.active {
                        LabeledContent("Video",value:desk.live.size)
                        if desk.live.shutterMS > 0 {
                            LabeledContent("Front shutter",value:String(format:"1/%.0fs (%.1f ms) · ISO %.0f",1000.0/max(desk.live.shutterMS,0.1),desk.live.shutterMS,desk.live.iso)).monospacedDigit()
                        }
                        LabeledContent("Hardware budget",value:"\(Int(desk.live.hardwareCost*100))%")
                        LabeledContent("Microphone",value:desk.live.sound ? "On":"Off")
                    }
                    Text("Keep both lenses clear. Hold the phone in your shooting orientation before starting. Only the selfie preview is mirrored.").foregroundStyle(.secondary)
                }
                if desk.live.active {
                    Section("Depth coverage") {
                        ForEach(["TrueDepth","LiDAR"],id:\.self) {k in
                            LabeledContent(k,value:desk.live.coverageString(k)).monospacedDigit()
                        }
                        Text("The percentage estimates how much of the image returned a distance. Open a saved take to view the measured surface and timing gaps.").foregroundStyle(.secondary)
                    }
                    Section("Samples in the past second"){
                        ForEach(["front","TrueDepth","rear","LiDAR","motion","gyro","accel","mag"],id:\.self){k in
                            LabeledContent(k,value:"\(desk.live.rates[k] ?? 0)").monospacedDigit()
                        }
                    }
                }
                Section("Storage and privacy"){
                    Text("Preview reads both cameras and motion sensors. The record button saves two videos, two depth streams, calibration and movement data in Files. Sound is optional. Nothing is uploaded by this app.")
                    Text("Both cameras can see your surroundings. Share the whole take folder only with people you trust. Allow about 1.3 GB per minute for HD.")
                }
                Section("For the best track"){
                    Text("Light your face from the side. Keep the rear camera aimed at something with detail and texture, such as a shelf. Keep people and reflective surfaces out of the rear view where possible.")
                    Text("Turn slowly and keep the phone upright. A short test with a small sideways move gives the tracker useful depth information.")
                }
            }.navigationTitle("Sensor check").navigationBarTitleDisplayMode(.inline)
            .toolbar{ToolbarItem(placement:.confirmationAction){Button("Done"){dismiss()}}}
        }
    }
}
struct TakeList:View {
    @ObservedObject var desk:Desk
    @Environment(\.dismiss) var dismiss
    var body:some View {
        NavigationStack {
            Group{
                if desk.takes.isEmpty {
                    ContentUnavailableView("No takes yet",systemImage:"movieclapper",description:Text("Start a preview, wait for the sensors and press Record."))
                } else {
                    List{ForEach(desk.takes,id:\.self){ folder in
                        NavigationLink {TakeView(dir:folder,onDelete:{
                            try? FileManager.default.removeItem(at:folder)
                            desk.reload()
                        })} label:{
                            Label(folder.lastPathComponent,systemImage:"film.stack").font(.subheadline).padding(.vertical,6)
                        }
                    }.onDelete{ idx in
                        for i in idx { try? FileManager.default.removeItem(at:desk.takes[i]) }
                        desk.reload()
                    }}
                }
            }.navigationTitle("Takes").toolbar{ToolbarItem(placement:.confirmationAction){Button("Done"){dismiss()}}}
        }.onAppear{desk.reload()}
    }
}
struct TakeView:View {
    @Environment(\.dismiss) var dismiss
    let dir:URL
    var onDelete:(()->Void)? = nil
    @State private var meta=[String:Any]()
    @State private var player:AVPlayer?
    @State private var view="front"
    @State private var reviewSeconds=0.0
    @State private var share=false
    @State private var confirmDelete=false
    private var stream:URL{dir.appendingPathComponent(view+".mov")}
    func update(){
        rememberTime()
        player=FileManager.default.fileExists(atPath:stream.path) ? AVPlayer(url:stream):nil
        if reviewSeconds>0 {player?.seek(to:CMTime(seconds:reviewSeconds,preferredTimescale:60000))}
    }
    private func rememberTime(){
        player?.pause()
        if let t=player?.currentTime().seconds, t.isFinite {reviewSeconds=max(0,t)}
    }
    var body:some View {
        ScrollView {
            VStack(alignment:.leading,spacing:18) {
                Picker("Play",selection:$view){Text("Front").tag("front");Text("Rear").tag("rear")}.pickerStyle(.segmented)
                if let player {VideoPlayer(player:player).frame(height:280).clipShape(RoundedRectangle(cornerRadius:12))}
                if meta["counts"] != nil {
                    NavigationLink {
                        DepthInspector(dir:dir,initialSeconds:reviewSeconds)
                    } label:{
                        Label("Inspect depth in 3D",systemImage:"cube.transparent")
                            .frame(maxWidth:.infinity,minHeight:34)
                    }.buttonStyle(.borderedProminent).foregroundStyle(.black)
                    .simultaneousGesture(TapGesture().onEnded{rememberTime()})
                }
                Text(dir.lastPathComponent).font(.headline)
                if let issues=meta["issues"] as? [String], !issues.isEmpty {Text(issues.joined(separator:" ")).foregroundStyle(.orange)}
                if let counts=meta["counts"] as? [String:Int] {
                    LabeledContent("Duration",value:timeText(meta["seconds"] as? Double ?? 0))
                    ForEach(["front","TrueDepth","rear","LiDAR","motion"],id:\.self){k in LabeledContent(k,value:"\(counts[k] ?? 0) samples")}
                } else {Text("This take was interrupted. Check the folder in Files.").foregroundStyle(.orange)}
                Button{share=true}label:{Label("Share take folder",systemImage:"square.and.arrow.up").frame(maxWidth:.infinity,minHeight:34)}.buttonStyle(.bordered)
                if onDelete != nil {
                    Button(role:.destructive){confirmDelete=true}label:{Label("Delete take",systemImage:"trash").frame(maxWidth:.infinity,minHeight:34)}.buttonStyle(.bordered)
                }
                Text("You can also copy this folder from Files › On My iPhone › DepthStage. Both camera videos and depth data are included.").font(.footnote).foregroundStyle(.secondary)
            }.padding(20)
        }.navigationTitle("Take details").navigationBarTitleDisplayMode(.inline)
        .confirmationDialog("Delete this take from your iPhone?",isPresented:$confirmDelete,titleVisibility:.visible){
            Button("Delete take",role:.destructive){player?.pause();onDelete?();dismiss()}
        }
        .onAppear{if let data=try? Data(contentsOf:dir.appendingPathComponent("take.json")),let parsed=try? JSONSerialization.jsonObject(with:data) as? [String:Any]{meta=parsed};update()}
        .onChange(of:view){_,_ in update()}.onDisappear{rememberTime();player=nil}
        .sheet(isPresented:$share){FolderShare(dir:dir)}
    }
}
struct FolderShare:UIViewControllerRepresentable {
    let dir:URL
    func makeUIViewController(context:Context)->UIActivityViewController {UIActivityViewController(activityItems:[dir],applicationActivities:nil)}
    func updateUIViewController(_ controller:UIActivityViewController,context:Context){}
}
