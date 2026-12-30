import SwiftUI
import AVFoundation
import AVKit

@main struct DepthStageApp: App {
    var body: some Scene {
        WindowGroup { StudioView().preferredColorScheme(.dark).tint(.signal) }
    }
}
extension Color {
    static let signal=Color(red:0.79,green:0.97,blue:0.55)
    static let graphite=Color(red:0.058,green:0.066,blue:0.075)
}
func timeText(_ value:Double)->String {
    let n=Int(max(0,value)*10)
    return String(format:"%02d:%02d.%d",n/600,(n/10)%60,n%10)
}
final class FrameSink:ObservableObject { @Published var image:CGImage? }
final class Desk:ObservableObject {
    @Published var live=Live()
    @Published var monitor=Monitor.person
    @Published var requesting=false
    @Published var warning:String?
    @Published var report="Checking this iPhone…"
    @Published var takes=[URL]()
    let screen=FrameSink()
    let engine=CameraEngine()
    private var last:URL?
    private var taskID:UIBackgroundTaskIdentifier = .invalid
    init(){
        engine.onImage = { [weak self] im in self?.screen.image=im }
        engine.onState = { [weak self] s in
            guard let self else{return}
            if s.item != last {last=s.item;reload()}
            if let error=s.error,self.live.error != error {warning=error}
            self.live=s
            UIApplication.shared.isIdleTimerDisabled=s.active
            if !s.finishing && !s.recording && taskID != .invalid {UIApplication.shared.endBackgroundTask(taskID);taskID = .invalid}
        }
        reload()
        DispatchQueue.global(qos:.userInitiated).async{[weak self] in
            let value=Probe.scan()
            DispatchQueue.main.async{[weak self] in self?.report=value}
        }
    }
    func reload(){
        takes=((try? FileManager.default.contentsOfDirectory(at:URL.store,includingPropertiesForKeys:nil)) ?? [])
            .filter{$0.lastPathComponent.hasPrefix("Take ") && FileManager.default.fileExists(atPath:$0.appendingPathComponent("take.json").path)}
            .sorted{$0.lastPathComponent>$1.lastPathComponent}
    }
    @MainActor func preview(high:Bool,sound:Bool,crispShutter:Bool=true){
        guard !requesting && !live.active else{return}
        requesting=true
        Task {
            let camera=await AVCaptureDevice.requestAccess(for:.video)
            var mic=false
            if camera && sound {mic=await AVCaptureDevice.requestAccess(for:.audio)}
            requesting=false
            guard camera else {warning="Camera access is off. Allow DepthStage in Settings to check the sensors.";return}
            guard UIApplication.shared.applicationState != .background else{return}
            live.busy=true
            engine.open(high:high,sound:mic,crispShutter:crispShutter)
        }
    }
    func background() {
        if live.recording || live.finishing {
            taskID=UIApplication.shared.beginBackgroundTask(withName:"Finish take") { [weak self] in
                if let self,taskID != .invalid {UIApplication.shared.endBackgroundTask(taskID);taskID = .invalid}
            }
        }
        engine.stop()
    }
}
struct Feed:View {
    @ObservedObject var screen:FrameSink
    let mirror:Bool
    var body:some View {
        ZStack {
            Color.black
            if let image=screen.image {
                Image(decorative:image,scale:1).resizable().scaledToFit().scaleEffect(x:mirror ? -1:1,y:1)
            }else {ProgressView().tint(.white)}
        }.clipped()
    }
}

struct StudioView:View {
    @StateObject private var desk=Desk()
    @Environment(\.scenePhase) private var phase
    @AppStorage("high") private var high=false
    @AppStorage("mic") private var mic=true
    @AppStorage("crispShutter") private var crispShutter=false
    @State private var library=false
    @State private var details=false
    @State private var confirming=false
    private var live:Live {desk.live}
    private var locked:Bool {live.recording || live.finishing || live.busy || desk.requesting}
    var body:some View {
        GeometryReader { g in
            let wide=g.size.width>g.size.height
            ZStack {
                Color.graphite.ignoresSafeArea()
                if live.active {studio(wide:wide)}
                else {welcome(wide:wide)}
            }.animation(.easeOut(duration:0.2),value:live.active)
        }
        .onChange(of:phase){_,n in if n == .background {desk.background()}}
        .onChange(of:desk.monitor){_,n in desk.engine.monitor(n)}
        .onChange(of:live.recording){_,_ in confirming=false}
        .sheet(isPresented:$library){TakeList(desk:desk)}
        .sheet(isPresented:$details){Details(desk:desk)}
        .alert("DepthStage",isPresented:Binding(get:{desk.warning != nil},set:{if !$0 {desk.warning=nil}})){
            if AVCaptureDevice.authorizationStatus(for:.video) == .denied {
                Button("Open Settings"){if let u=URL(string:UIApplication.openSettingsURLString){UIApplication.shared.open(u)}}
            }
            Button("OK"){desk.warning=nil}
        }message:{Text(desk.warning ?? "")}
    }
    private func libraryButton()->some View{
        Button{desk.reload();library=true} label:{Image(systemName:"rectangle.stack").frame(width:44,height:44)}
        .accessibilityLabel("Saved takes").disabled(locked)
    }
    private var header:some View{
        HStack(spacing:10) {
            Image(systemName:"viewfinder.circle.fill").font(.title2).foregroundStyle(Color.signal)
            Text("DepthStage").font(.title3.weight(.semibold)).tracking(-0.5)
            Spacer()
            Button{details=true}label:{Image(systemName:"info.circle").frame(width:44,height:44)}.accessibilityLabel("How capture works")
            libraryButton()
        }.foregroundStyle(.white)
    }
    private func welcome(wide:Bool)->some View{
        ViewThatFits(in:.vertical) {
            VStack(spacing:0){header;Spacer(minLength:10);welcomeContent(wide:wide);Spacer(minLength:14);startButton}
            ScrollView{VStack(spacing:20){header;welcomeContent(wide:wide);startButton}}
        }.padding(.horizontal,22).padding(.vertical,8).frame(maxWidth:770)
    }
    @ViewBuilder private func welcomeContent(wide:Bool)->some View {
        let layout=wide ? AnyLayout(HStackLayout(alignment:.center,spacing:28)):AnyLayout(VStackLayout(alignment:.leading,spacing:26))
        layout {
            VStack(alignment:.leading,spacing:14) {
                if !wide {Lenses().frame(height:114).padding(.bottom,4)}
                Text("Two cameras.\nOne take.").font(.system(size:wide ? 32:44,weight:.semibold,design:.rounded)).tracking(-1.4).lineSpacing(-3).fixedSize(horizontal:false,vertical:true)
                Text("TrueDepth captures you. The rear camera and LiDAR track the room as you move.").font(.callout).foregroundStyle(.secondary).fixedSize(horizontal:false,vertical:true)
            }.frame(maxWidth:.infinity,alignment:.leading)
            VStack(alignment:.leading,spacing:14) {
                Picker("Selfie format",selection:$high){
                    Text("HD · 640×360 depth").tag(false);Text("4K · 320×180 depth").tag(true)
                }.pickerStyle(.segmented).frame(minHeight:35)
                if high {
                    Text("4K records sharper video with quarter-resolution front depth.").font(.caption).foregroundStyle(.orange)
                }
                Toggle(isOn:$mic){Label("Record sound",systemImage:mic ? "mic.fill":"mic.slash.fill")}.font(.body)
                Toggle(isOn:$crispShutter){Label("Crisp hair shutter (1/60s, bright rooms)",systemImage:"camera.shutter.button")}.font(.body)
                if let item=live.item {
                    Button{desk.reload();library=true}label:{Label("Open "+item.lastPathComponent,systemImage:"checkmark.circle").font(.footnote).lineLimit(1)}
                } else {
                    Text("Takes stay in Files on this iPhone.").font(.footnote).foregroundStyle(.secondary)
                }
            }.padding(15).background(.white.opacity(0.055),in:RoundedRectangle(cornerRadius:20))
            .frame(maxWidth:.infinity,alignment:.leading).disabled(locked)
        }
    }
    private var startButton:some View{
        Button{desk.preview(high:high,sound:mic,crispShutter:crispShutter)}label:{
            HStack{
                if locked {ProgressView().tint(.black)}
                else {Image(systemName:"camera.viewfinder")}
                Text(locked ? (live.finishing ? "Saving take…":"Connecting…"):"Start preview")
            }.font(.headline).foregroundStyle(.black).frame(maxWidth:.infinity,minHeight:52)
            .background(Color.signal,in:Capsule())
        }.buttonStyle(.plain).disabled(locked)
    }
    private func studio(wide:Bool)->some View {
        ZStack {
            Feed(screen:desk.screen,mirror:desk.monitor.front).ignoresSafeArea()
            LinearGradient(colors:[.black.opacity(0.78),.clear,.clear,.black.opacity(0.75)],startPoint:.top,endPoint:.bottom).ignoresSafeArea().allowsHitTesting(false)
            VStack(spacing:7) {
                HStack(spacing:6) {
                    Button{desk.engine.stop()}label:{Image(systemName:"xmark").font(.body.weight(.semibold)).frame(width:44,height:44)}.disabled(locked).accessibilityLabel("Close preview")
                    Text(live.size).font(.system(.caption,design:.monospaced,weight:.medium))
                    Image(systemName:live.sound ? "mic.fill":"mic.slash.fill").foregroundStyle(live.sound ? .white:.orange).font(.caption)
                    Spacer()
                    if live.recording || live.finishing {
                        HStack(spacing:6){Circle().fill(.red).frame(width:8,height:8);Text(timeText(live.elapsed)).monospacedDigit()}.font(.callout.bold()).padding(.horizontal,12).padding(.vertical,7).background(.black.opacity(0.58),in:Capsule())
                    }else{
                        Button{details=true}label:{Image(systemName:"waveform.path.ecg").frame(width:44,height:44)}.accessibilityLabel("Sensor status")
                        libraryButton()
                    }
                }.padding(.horizontal,10)
                if !wide {metrics}
                Spacer(minLength:0)
                if wide {HStack{VStack(alignment:.leading,spacing:10){metrics;selector;status}.frame(maxWidth:450); Spacer();recordButton}.padding(.horizontal,20)}
                else {VStack(spacing:13){status;selector;HStack{Spacer();recordButton;Spacer()}}.padding(.horizontal,16)}
            }.padding(.bottom,wide ? 4:10).foregroundStyle(.white)
        }
    }
    private func depthMeter(_ key:String) -> some View {
        let warning=live.weak(key)
        let count=live.rates[key] ?? 0
        return HStack(spacing:4) {
            Circle().fill(warning ? Color.orange : .signal).frame(width:6,height:6)
            Text(key)
            Text("\(count)").fontWeight(.semibold)
            Text(live.coverageString(key)).foregroundStyle(warning ? .orange : Color.signal)
        }.monospacedDigit().accessibilityElement(children:.ignore)
            .accessibilityLabel("\(key), \(count) samples per second, \(live.coverageString(key)) valid depth")
    }
    private var metrics:some View {
        VStack(spacing:4) {
            ViewThatFits(in:.horizontal) {
                HStack(spacing:14){depthMeter("TrueDepth");depthMeter("LiDAR")}
                VStack(spacing:5){depthMeter("TrueDepth");depthMeter("LiDAR")}
            }
            HStack(spacing:14) {
                Text("Motion \(live.rates["motion"] ?? 0) Hz")
                if live.shutterMS > 0 {
                    Text(String(format:"1/%.0f s · ISO %.0f",1000.0/max(live.shutterMS,0.1),live.iso))
                        .foregroundStyle(live.iso>1200 ? Color.orange : .secondary)
                }
            }.monospacedDigit().foregroundStyle(.secondary)
        }.font(.caption).padding(.horizontal,12).padding(.vertical,8)
            .background(.black.opacity(0.66),in:RoundedRectangle(cornerRadius:15))
    }
    private var status:some View {
        let normal = live.recording ? "Recording both cameras" : (live.item == nil ? "Ready to record" : "Take saved")
        return Text(live.finishing ? "Saving take…" : (!live.ready ? live.hint : (live.depthTip ?? normal)))
            .font(.footnote.weight(.medium)).multilineTextAlignment(.center)
            .padding(.horizontal,10).padding(.vertical,5).background(.black.opacity(0.45),in:Capsule())
    }
    private var selector:some View {
        Picker("Monitor",selection:$desk.monitor){ForEach(Monitor.allCases){view in Text(view.rawValue).tag(view)}}.pickerStyle(.segmented)
            .padding(3).background(.ultraThinMaterial,in:RoundedRectangle(cornerRadius:12))
    }
    private var recordButton:some View {
        let stop=live.recording
        return Button{
            guard !confirming else{return}
            confirming=true
            desk.engine.toggleRecord()
            DispatchQueue.main.asyncAfter(deadline:.now()+0.65){confirming=false}
        }label:{
            ZStack{
                Circle().stroke(.white,lineWidth:3.5).frame(width:72,height:72)
                if live.finishing {ProgressView().tint(.white)}
                else {RoundedRectangle(cornerRadius:stop ? 5:32).fill(.red).frame(width:stop ? 29:61,height:stop ? 29:61)}
            }.padding(4).contentShape(Circle())
        }.buttonStyle(.plain).disabled(confirming || (!stop && !live.ready) || live.finishing)
        .opacity(stop || live.ready || live.finishing ? 1:0.48)
        .accessibilityLabel(stop ? "Stop recording":"Record take").animation(.snappy(duration:0.2),value:stop)
    }
}
struct Lenses:View {
    var body:some View{
        Canvas{ctx,size in
            let side=min(size.height,size.width*0.6)
            for i in 0..<2{
                let shift=side*0.67*CGFloat(i)
                for x in -7...7 {for y in -7...7 {
                    let d=sqrt(Double(x*x+y*y))
                    guard d<=7.1 else{continue}
                    let r=side*0.020*(1-0.062*d)
                    let point=CGPoint(x:side*(0.5+CGFloat(x)/15)+shift,y:size.height/2+side*CGFloat(y)/15)
                    ctx.fill(Path(ellipseIn:CGRect(x:point.x-r,y:point.y-r,width:r*2,height:r*2)),with:.color(i==0 ? .signal:.mint.opacity(0.8)))
                }}
            }
        }.accessibilityHidden(true)
    }
}
