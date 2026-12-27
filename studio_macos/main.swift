import Cocoa
import WebKit

final class Studio: NSObject, NSApplicationDelegate, WKNavigationDelegate, WKUIDelegate, WKDownloadDelegate, WKScriptMessageHandler {
    let process = Process()
    let pipe = Pipe()
    var window: NSWindow!
    var web: WKWebView!
    var home: URL?
    var quitting = false
    var downloads: [WKDownload:URL] = [:]

    func applicationDidFinishLaunching(_ notification: Notification) {
        let menu = NSMenu()
        let app = NSMenu()
        let root = NSMenuItem()
        menu.addItem(root)
        root.submenu = app
        app.addItem(withTitle:"Open in Browser", action:#selector(openBrowser), keyEquivalent:"b").target = self
        app.addItem(withTitle:"Quit Nutus Studio",action:#selector(NSApplication.terminate(_:)),keyEquivalent:"q")
        let edit = NSMenu(title:"Edit")
        let e = NSMenuItem()
        menu.addItem(e)
        e.submenu = edit
        for (name, action, key) in [("Undo","undo:","z"),("Cut","cut:","x"),("Copy","copy:","c"),("Paste","paste:","v"),("Select All","selectAll:","a")] {
            edit.addItem(withTitle:name,action:Selector(action),keyEquivalent:key)
        }
        NSApp.mainMenu = menu
        let screen = NSScreen.main!.visibleFrame
        let size = NSRect(x:0, y:0, width:min(1440,screen.width-36), height:min(960,screen.height-66))
        window = NSWindow(contentRect:size,styleMask:[.titled,.resizable,.closable,.miniaturizable],backing:.buffered,defer:false)
        window.minSize=NSSize(width:720,height:580)
        window.title="Nutus Studio"
        window.isReleasedWhenClosed=false
        window.center()
        web=WKWebView(frame:size)
        web.configuration.userContentController.add(self, name:"pickFile")
        web.uiDelegate=self
        web.navigationDelegate=self
        window.contentView=web
        window.makeKeyAndOrderFront(nil)
        NSApp.activate(ignoringOtherApps:true)
        web.loadHTMLString("<body style='background:#f7f7f5;text-align:center;padding-top:25vh;color:#373737;font:18px system-ui'><b>Nutus Studio</b><p style='font-size:14px'>Starting the local analysis service…</p></body>",baseURL:nil)
        do {
            let resources=Bundle.main.resourceURL!
            let settings=try Data(contentsOf:resources.appendingPathComponent("local.json"))
            guard let info=try JSONSerialization.jsonObject(with:settings) as? [String:String],
                  let python=info["python"],let out=info["output"] else { fail("Local settings are missing.");return }
            let source=resources.appendingPathComponent("Nutus")
            process.executableURL=URL(fileURLWithPath:python)
            var args=["-B", source.appendingPathComponent("nutus.py").path,"studio","--no-browser","--out",out]
            if let demo=info["demo"]{args+=["--demo",demo]}
            process.arguments=args
            process.currentDirectoryURL=source
            process.standardOutput=pipe
            process.terminationHandler={ [weak self] _ in
                DispatchQueue.main.async {
                    if let me=self, !me.quitting {me.fail("The analysis service stopped. Check the Python environment and output folder permissions.")}
                }
            }
            try process.run()
            DispatchQueue.global().async { [weak self] in
                guard let handle=self?.pipe.fileHandleForReading else {return}
                var buffer=Data()
                while true {
                    let chunk=handle.availableData
                    if chunk.isEmpty {return}
                    buffer.append(chunk)
                    if let text=String(data:buffer,encoding:.utf8),
                       let line=text.components(separatedBy:"\n").first(where:{$0.hasPrefix("Nutus Studio http://127.0.0.1:")}),
                       let u=URL(string:String(line.dropFirst("Nutus Studio ".count))) {
                        DispatchQueue.main.async { self?.home=u;self?.web.load(URLRequest(url:u)) }
                        return
                    }
                }
            }
        } catch {fail(error.localizedDescription)}
    }
    func userContentController(_ controller: WKUserContentController, didReceive message: WKScriptMessage) {
        guard message.name=="pickFile", message.frameInfo.isMainFrame,
              let origin=message.frameInfo.request.url,origin.host=="127.0.0.1",origin.port==home?.port else {return}
        let panel=NSOpenPanel()
        panel.title = (message.body as? String)=="background" ? "Choose a background" : "Open video"
        panel.canChooseDirectories=false
        panel.allowsMultipleSelection=false
        panel.beginSheetModal(for:window) { result in
            if result == .OK,let path=panel.url?.path {
                self.web.callAsyncJavaScript("window.pickedFile(path)",arguments:["path":path],in:nil,in:.page,completionHandler:nil)
            }
        }
    }
    @objc func openBrowser() { if let u=home {NSWorkspace.shared.open(u)} }
    func fail(_ msg:String) {
        let a=NSAlert();a.messageText="Nutus Studio";a.informativeText=msg;a.runModal()
        NSApp.terminate(nil)
    }
    func applicationShouldTerminateAfterLastWindowClosed(_ sender:NSApplication)->Bool {true}
    func applicationWillTerminate(_ note:Notification) {
        quitting=true
        if process.isRunning { process.interrupt() }
    }
    func webView(_ webView: WKWebView, decidePolicyFor action: WKNavigationAction,
                 decisionHandler: @escaping (WKNavigationActionPolicy) -> Void) {
        guard let url=action.request.url else {decisionHandler(.cancel);return}
        if url.scheme=="about" || (url.host=="127.0.0.1" && url.port==home?.port && url.scheme=="http") {decisionHandler(.allow)}
        else if url.scheme=="blob" && action.shouldPerformDownload {decisionHandler(.download)}
        else {decisionHandler(.cancel)}
    }
    func webView(_ webView: WKWebView, navigationAction: WKNavigationAction, didBecome download: WKDownload) {download.delegate=self}
    func download(_ download: WKDownload, decideDestinationUsing response: URLResponse, suggestedFilename: String,
                  completionHandler: @escaping (URL?) -> Void) {
        let save=NSSavePanel()
        save.nameFieldStringValue=(suggestedFilename as NSString).lastPathComponent
        save.beginSheetModal(for:window) {result in
            guard result == .OK,let dest=save.url else {completionHandler(nil);return}
            let temp=FileManager.default.temporaryDirectory.appendingPathComponent(UUID().uuidString)
            self.downloads[download]=dest
            self.downloadTemp[download]=temp
            completionHandler(temp)
        }
    }
    var downloadTemp:[WKDownload:URL]=[:]
    func downloadDidFinish(_ download:WKDownload) {
        guard let dest=downloads.removeValue(forKey:download),let temp=downloadTemp.removeValue(forKey:download) else {return}
        defer{try? FileManager.default.removeItem(at:temp)}
        do { try Data(contentsOf:temp,options:.mappedIfSafe).write(to:dest,options:.atomic) }
        catch { NSAlert(error:error).runModal() }
    }
    func download(_ download: WKDownload, didFailWithError error: Error, resumeData: Data?) {
        downloads[download]=nil
        if let temp=downloadTemp.removeValue(forKey:download){try? FileManager.default.removeItem(at:temp)}
        NSAlert(error:error).runModal()
    }
    func webView(_ webView: WKWebView,runOpenPanelWith parameters: WKOpenPanelParameters,
                 initiatedByFrame frame: WKFrameInfo,completionHandler: @escaping ([URL]?) -> Void) {
        let picker=NSOpenPanel()
        picker.canChooseDirectories=false
        picker.beginSheetModal(for:window){result in completionHandler(result == .OK ? picker.urls : nil)}
    }
}
let app=NSApplication.shared
let delegate=Studio()
app.delegate=delegate
app.setActivationPolicy(.regular)
app.run()
