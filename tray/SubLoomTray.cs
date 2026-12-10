using System;
using System.Collections.Generic;
using System.ComponentModel;
using System.Diagnostics;
using System.Drawing;
using System.IO;
using System.Net;
using System.Runtime.InteropServices;
using System.Text;
using System.Threading;
using System.Threading.Tasks;
using System.Web.Script.Serialization;
using System.Windows.Forms;
using Microsoft.Win32.SafeHandles;

namespace SubLoom
{
    internal sealed class WinJobObject : IDisposable
    {
        private readonly SafeFileHandle job;
        private SafeWaitHandle process;

        [StructLayout(LayoutKind.Sequential)]
        private struct BasicLimits
        {
            public long PerProcessUserTimeLimit, PerJobUserTimeLimit;
            public uint LimitFlags;
            public UIntPtr MinimumWorkingSetSize, MaximumWorkingSetSize;
            public uint ActiveProcessLimit;
            public UIntPtr Affinity;
            public uint PriorityClass, SchedulingClass;
        }

        [StructLayout(LayoutKind.Sequential)]
        private struct ExtendedLimits
        {
            public BasicLimits Basic;
            // IO_COUNTERS, followed by the four job/process memory limits.
            public ulong ReadOperations, WriteOperations, OtherOperations, ReadBytes, WriteBytes, OtherBytes;
            public UIntPtr ProcessMemoryLimit, JobMemoryLimit, PeakProcessMemory, PeakJobMemory;
        }

        [StructLayout(LayoutKind.Sequential)]
        private struct SecurityAttributes
        {
            public int Length;
            public IntPtr SecurityDescriptor;
            [MarshalAs(UnmanagedType.Bool)] public bool InheritHandle;
        }

        [StructLayout(LayoutKind.Sequential)]
        private struct StartupInfo
        {
            public int Size;
            public IntPtr Reserved, Desktop, Title;
            public uint X, Y, XSize, YSize, XChars, YChars, FillAttribute, Flags;
            public ushort ShowWindow, ReservedSize;
            public IntPtr ReservedData, Input, Output, Error;
        }

        [StructLayout(LayoutKind.Sequential)]
        private struct ProcessInfo
        {
            public IntPtr Process, Thread;
            public uint ProcessId, ThreadId;
        }

        [DllImport("kernel32.dll", SetLastError = true, CharSet = CharSet.Unicode)]
        private static extern SafeFileHandle CreateJobObject(IntPtr attributes, string name);

        [DllImport("kernel32.dll", SetLastError = true)]
        private static extern bool SetInformationJobObject(SafeFileHandle job, int infoClass, ref ExtendedLimits limits, uint size);

        [DllImport("kernel32.dll", SetLastError = true)]
        private static extern bool AssignProcessToJobObject(SafeFileHandle job, SafeWaitHandle child);

        [DllImport("kernel32.dll", SetLastError = true, CharSet = CharSet.Unicode)]
        private static extern SafeFileHandle CreateFile(string file, uint access, uint share,
            ref SecurityAttributes attributes, uint disposition, uint flags, IntPtr template);

        [DllImport("kernel32.dll", SetLastError = true, CharSet = CharSet.Unicode)]
        private static extern bool CreateProcess(string application, StringBuilder command,
            IntPtr processAttributes, IntPtr threadAttributes, bool inheritHandles, uint flags,
            IntPtr environment, string directory, ref StartupInfo startup, out ProcessInfo child);

        [DllImport("kernel32.dll", SetLastError = true)]
        private static extern uint ResumeThread(SafeWaitHandle thread);

        [DllImport("kernel32.dll", SetLastError = true)]
        private static extern bool TerminateProcess(SafeWaitHandle child, uint exitCode);

        [DllImport("kernel32.dll")]
        private static extern uint WaitForSingleObject(SafeWaitHandle handle, uint milliseconds);

        public WinJobObject()
        {
            job = CreateJobObject(IntPtr.Zero, null);
            if (job.IsInvalid) throw new Win32Exception();
            var limits = new ExtendedLimits();
            limits.Basic.LimitFlags = 0x2000; // JOB_OBJECT_LIMIT_KILL_ON_JOB_CLOSE
            if (!SetInformationJobObject(job, 9, ref limits, (uint)Marshal.SizeOf(limits)))
            {
                var error = new Win32Exception();
                job.Dispose();
                throw error;
            }
        }

        public bool Running { get { return process != null && WaitForSingleObject(process, 0) == 258; } }

        public void Start(string python, string root, string mode, string logPath)
        {
            var attributes = new SecurityAttributes { Length = Marshal.SizeOf(typeof(SecurityAttributes)), InheritHandle = true };
            const uint shareAll = 7;
            const uint openExisting = 3;
            const uint openAlways = 4;
            using (var log = CreateFile(logPath, 4 /* FILE_APPEND_DATA */, shareAll, ref attributes, openAlways, 0, IntPtr.Zero))
            using (var input = CreateFile("NUL", 0x80000000 /* GENERIC_READ */, shareAll, ref attributes, openExisting, 0, IntPtr.Zero))
            {
                if (log.IsInvalid || input.IsInvalid) throw new Win32Exception("Could not open the server log or input handle.");
                var startup = new StartupInfo
                {
                    Size = Marshal.SizeOf(typeof(StartupInfo)),
                    Flags = 0x100, // STARTF_USESTDHANDLES
                    Input = input.DangerousGetHandle(),
                    Output = log.DangerousGetHandle(),
                    Error = log.DangerousGetHandle()
                };
                var command = new StringBuilder("\"" + python + "\" -X utf8 -m Engine.live_server --port 8766 --translator " + mode);
                ProcessInfo child;
                const uint createSuspended = 0x00000004;
                const uint createNoWindow = 0x08000000;
                // Assign the suspended venv launcher before it can spawn the actual Python interpreter.
                if (!CreateProcess(python, command, IntPtr.Zero, IntPtr.Zero, true,
                    createSuspended | createNoWindow, IntPtr.Zero, root, ref startup, out child))
                    throw new Win32Exception();

                process = new SafeWaitHandle(child.Process, true);
                using (var thread = new SafeWaitHandle(child.Thread, true))
                {
                    if (!AssignProcessToJobObject(job, process) || ResumeThread(thread) == uint.MaxValue)
                    {
                        var error = new Win32Exception();
                        TerminateProcess(process, 1);
                        throw error;
                    }
                }
            }
        }

        public void Dispose()
        {
            job.Dispose();
            if (process != null)
            {
                WaitForSingleObject(process, 2000);
                process.Dispose();
                process = null;
            }
        }
    }

    internal sealed class TrayContext : ApplicationContext
    {
        internal const string ConsoleUrl = "http://127.0.0.1:8766";
        private const uint MoveFileReplaceExisting = 0x00000001;
        private readonly string root, python, logPath, configPath;
        private readonly ContextMenuStrip menu = new ContextMenuStrip();
        private readonly ToolStripMenuItem status = new ToolStripMenuItem { Enabled = false };
        private readonly Dictionary<string, ToolStripMenuItem> modes = new Dictionary<string, ToolStripMenuItem>();
        private readonly NotifyIcon tray;
        private readonly Icon icon;
        private readonly System.Windows.Forms.Timer timer = new System.Windows.Forms.Timer { Interval = 1800 };
        private WinJobObject server;
        private string mode = "auto";
        private bool polling, closing;

        [DllImport("kernel32.dll", CharSet = CharSet.Unicode, SetLastError = true)]
        private static extern bool MoveFileEx(string source, string destination, uint flags);

        public TrayContext(string root, string python)
        {
            this.root = root;
            this.python = python;
            logPath = Path.Combine(root, "Cache", "tray-server.log");
            configPath = Path.Combine(root, "Cache", "tray-config.json");
            menu.Items.Add(status);
            menu.Items.Add(new ToolStripSeparator());
            menu.Items.Add("Open Web Console", null, (s, e) => Open(ConsoleUrl));
            var translators = new ToolStripMenuItem("Switch Translator");
            AddMode(translators, "auto", "Auto");
            AddMode(translators, "local", "Local GPU");
            AddMode(translators, "google", "Free Google Translate (No-GPU)");
            mode = LoadMode();
            menu.Items.Add(translators);
            menu.Items.Add("Restart Server", null, (s, e) => RestartServer());
            menu.Items.Add("Open Log File", null, (s, e) => Open(logPath));
            menu.Items.Add("Open Extension Folder", null, (s, e) => Open(Path.Combine(root, "Extension")));
            menu.Items.Add(new ToolStripSeparator());
            menu.Items.Add("Quit", null, (s, e) => ExitThread());

            icon = Icon.ExtractAssociatedIcon(Application.ExecutablePath);
            tray = new NotifyIcon { Icon = icon ?? SystemIcons.Application, ContextMenuStrip = menu, Visible = true };
            tray.DoubleClick += (s, e) => Open(ConsoleUrl);
            timer.Tick += (s, e) => PollHealth();
            RestartServer();
            timer.Start();
        }

        private void AddMode(ToolStripMenuItem parent, string key, string label)
        {
            var item = new ToolStripMenuItem(label, null, (s, e) =>
            {
                if (mode == key && server != null && server.Running) return;
                if (mode != key)
                {
                    mode = key;
                    SaveMode();
                }
                RestartServer();
            }) { Checked = mode == key };
            modes.Add(key, item);
            parent.DropDownItems.Add(item);
        }

        private string LoadMode()
        {
            try
            {
                var data = new JavaScriptSerializer().Deserialize<Dictionary<string, object>>(File.ReadAllText(configPath));
                object value;
                if (data != null && data.TryGetValue("translator", out value) && value is string && modes.ContainsKey((string)value))
                    return (string)value;
            }
            catch (IOException) { }
            catch (UnauthorizedAccessException) { }
            catch (ArgumentException) { }
            catch (InvalidOperationException) { }
            return "auto";
        }

        private void SaveMode()
        {
            string tempPath = configPath + "." + Guid.NewGuid().ToString("N") + ".tmp";
            try
            {
                Directory.CreateDirectory(Path.GetDirectoryName(configPath));
                File.WriteAllText(tempPath, "{\"translator\":\"" + mode + "\"}");
                if (!MoveFileEx(tempPath, configPath, MoveFileReplaceExisting))
                    AppendLog("Could not save the translator mode (Win32 " + Marshal.GetLastWin32Error() + ").");
            }
            catch (IOException) { AppendLog("Could not save the translator mode."); }
            catch (UnauthorizedAccessException) { AppendLog("Could not save the translator mode."); }
            finally
            {
                try { File.Delete(tempPath); }
                catch (IOException) { }
                catch (UnauthorizedAccessException) { }
            }
        }

        private void SetStatus(string text)
        {
            status.Text = text;
            tray.Text = "SubLoom — " + text;
        }

        private void RestartServer()
        {
            StopServer();
            foreach (var item in modes) item.Value.Checked = item.Key == mode;
            SetStatus("Starting...");
            try
            {
                Directory.CreateDirectory(Path.GetDirectoryName(logPath));
                AppendLog("Starting live server (" + mode + ").");
                server = new WinJobObject();
                server.Start(python, root, mode, logPath);
            }
            catch (Exception ex)
            {
                StopServer();
                AppendLog(ex.Message);
                SetStatus("Stopped");
                tray.ShowBalloonTip(5000, "SubLoom", "The live server could not start. Open Log File for details.", ToolTipIcon.Error);
            }
        }

        private void StopServer()
        {
            if (server == null) return;
            server.Dispose();
            server = null;
        }

        private void AppendLog(string text)
        {
            try { File.AppendAllText(logPath, DateTime.Now.ToString("s") + " [tray] " + text + Environment.NewLine); }
            catch (IOException) { }
            catch (UnauthorizedAccessException) { }
        }

        private async void PollHealth()
        {
            var current = server;
            if (current == null || !current.Running)
            {
                StopServer();
                SetStatus("Stopped");
                return;
            }
            if (polling) return;
            polling = true;
            try
            {
                string result = await Task.Run(() => ReadHealth());
                if (!closing && server == current && current.Running) SetStatus(result);
            }
            finally { polling = false; }
        }

        private static string ReadHealth()
        {
            try
            {
                var request = (HttpWebRequest)WebRequest.Create(ConsoleUrl + "/health");
                request.Proxy = null;
                request.AllowAutoRedirect = false;
                request.Timeout = request.ReadWriteTimeout = 3000;
                using (var response = request.GetResponse())
                using (var stream = new StreamReader(response.GetResponseStream()))
                {
                    var data = new JavaScriptSerializer().Deserialize<Dictionary<string, object>>(stream.ReadToEnd());
                    object service, state, backend;
                    if (data == null || !data.TryGetValue("service", out service) || !Equals(service, "subloom") ||
                        !data.TryGetValue("status", out state) || !Equals(state, "ok")) return "Starting...";
                    data.TryGetValue("translator_backend", out backend);
                    if (Equals(backend, "google")) return "Ready — Free Google Translate";
                    if (Equals(backend, "openai")) return "Ready — OpenAI-compatible API";
                    return "Ready — Local GPU";
                }
            }
            catch (WebException) { return "Starting..."; }
            catch (IOException) { return "Starting..."; }
            catch (ArgumentException) { return "Starting..."; }
            catch (InvalidOperationException) { return "Starting..."; }
        }

        internal static void Open(string path)
        {
            try { Process.Start(new ProcessStartInfo(path) { UseShellExecute = true }); }
            catch (Win32Exception ex) { MessageBox.Show(ex.Message, "SubLoom", MessageBoxButtons.OK, MessageBoxIcon.Information); }
        }

        protected override void ExitThreadCore()
        {
            closing = true;
            timer.Stop();
            timer.Dispose();
            StopServer();
            tray.Visible = false;
            tray.Dispose();
            menu.Dispose();
            if (icon != null) icon.Dispose();
            base.ExitThreadCore();
        }
    }

    internal static class Program
    {
        [STAThread]
        private static void Main()
        {
            bool first;
            using (var mutex = new Mutex(false, @"Local\SubLoomTray_v1", out first))
            {
                if (!first) { TrayContext.Open(TrayContext.ConsoleUrl); return; }
                string root = AppDomain.CurrentDomain.BaseDirectory;
                string python = Path.Combine(root, "Engine", "venv", "Scripts", "python.exe");
                if (!File.Exists(python))
                {
                    var answer = MessageBox.Show("SubLoom needs a one-time setup. Run Install.bat now?", "SubLoom setup",
                        MessageBoxButtons.YesNo, MessageBoxIcon.Information);
                    if (answer == DialogResult.Yes) TrayContext.Open(Path.Combine(root, "Install.bat"));
                    return;
                }
                Application.EnableVisualStyles();
                Application.SetCompatibleTextRenderingDefault(false);
                Application.Run(new TrayContext(root, python));
            }
        }
    }
}
