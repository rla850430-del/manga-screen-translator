using System;
using System.Runtime.InteropServices;
using System.Text;

class J2KHost {
    [DllImport("J2KEngine.dll")] static extern int J2K_Initialize(IntPtr unused);
    [DllImport("J2KEngine.dll")] static extern int J2K_Terminate();
    [DllImport("J2KEngine.dll", CharSet=CharSet.Unicode, ExactSpelling=true)]
    static extern IntPtr J2K_TranslateMMNTW(IntPtr hwnd, string source);
    [DllImport("J2KEngine.dll")] static extern void J2K_FreeMem(IntPtr buffer);
    [DllImport("kernel32.dll", CharSet=CharSet.Unicode, SetLastError=true)]
    static extern IntPtr LoadLibraryW(string path);
    static int Main(string[] args) {
        if (args.Length != 1 || LoadLibraryW(args[0]) == IntPtr.Zero || J2K_Initialize(IntPtr.Zero) != 1) return 1;
        try {
            string line;
            while ((line = Console.ReadLine()) != null) {
                string source = Encoding.UTF8.GetString(Convert.FromBase64String(line));
                IntPtr result = J2K_TranslateMMNTW(IntPtr.Zero, source);
                if (result == IntPtr.Zero) return 2;
                try {
                    Console.WriteLine(Convert.ToBase64String(Encoding.UTF8.GetBytes(Marshal.PtrToStringUni(result))));
                    Console.Out.Flush();
                } finally { J2K_FreeMem(result); }
            }
        } finally { J2K_Terminate(); }
        return 0;
    }
}
