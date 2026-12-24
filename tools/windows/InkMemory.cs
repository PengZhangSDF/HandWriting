// SPDX-License-Identifier: AGPL-3.0-only
using System;
using System.Diagnostics;
using System.IO;
using System.Reflection;
using System.Text;
using System.Windows.Forms;

[assembly: AssemblyTitle("InkMemory")]
[assembly: AssemblyProduct("纸上 · 墨忆")]
[assembly: AssemblyVersion("1.4.0.0")]

internal static class InkMemory
{
    [STAThread]
    private static int Main(string[] args)
    {
        string root = AppDomain.CurrentDomain.BaseDirectory;
        bool check = args.Length == 1 && args[0] == "--check";
        try {
            var start = new ProcessStartInfo {
                FileName = Path.Combine(root, "runtime", "python.exe"),
                WorkingDirectory = root,
                Arguments = "-B -X utf8 " + (check ? "-m tools.windows.check" : "main.py"),
                UseShellExecute = false,
                CreateNoWindow = true,
                RedirectStandardError = true,
                StandardErrorEncoding = Encoding.UTF8
            };
            start.EnvironmentVariables["QT_PLUGIN_PATH"] = Path.Combine(root, "runtime", "Lib", "site-packages", "PySide6", "plugins");
            if (check) start.EnvironmentVariables["QT_QPA_PLATFORM"] = "offscreen";
            using (var process = Process.Start(start)) {
                string error = process.StandardError.ReadToEnd();
                process.WaitForExit();
                if (process.ExitCode != 0) {
                    if (check) return process.ExitCode;
                    if (error.Length > 1000) error = error.Substring(error.Length - 1000);
                    throw new InvalidOperationException(error);
                }
            }
            return 0;
        } catch (Exception e) {
            if (!check) MessageBox.Show("请将整个 ZIP 解压到可写目录，保留 runtime 文件夹。\n" + e.Message,
                                       "纸上 · 墨忆", MessageBoxButtons.OK, MessageBoxIcon.Error);
            return 1;
        }
    }
}
