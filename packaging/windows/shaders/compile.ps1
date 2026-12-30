# Runs on a computer with Windows: compile.ps1 <shaders.hlsl> <folder for the results>. compile.sh calls it.
# d3dcompiler_47.dll is a part of Windows and does the work of `fxc.exe /O3`, so nothing has to be installed.
param([Parameter(Mandatory)] [string] $source, [Parameter(Mandatory)] [string] $results)
$ErrorActionPreference = 'Stop'
Add-Type -TypeDefinition @'
using System;
using System.Runtime.InteropServices;
[ComImport, Guid("8BA5FB08-5195-40e2-AC58-0D989C3A0102"), InterfaceType(ComInterfaceType.InterfaceIsIUnknown)]
public interface IBlob {
    [PreserveSig] IntPtr GetBufferPointer();
    [PreserveSig] UIntPtr GetBufferSize();
}
public static class Shader {
    [DllImport("d3dcompiler_47.dll", CharSet = CharSet.Ansi)]
    static extern int D3DCompile(byte[] source, UIntPtr size, string name, IntPtr defines, IntPtr include, string entry, string target,
        uint flags, uint flags2, out IBlob code, out IBlob errors);
    static byte[] Bytes(IBlob blob) {
        var bytes = new byte[(int)blob.GetBufferSize()];
        Marshal.Copy(blob.GetBufferPointer(), bytes, 0, bytes.Length);
        return bytes;
    }
    public static byte[] Compile(byte[] source, string entry, string target) {
        const uint OPTIMIZATION_LEVEL3 = 1 << 15;
        IBlob code, errors;
        int result = D3DCompile(source, (UIntPtr)source.Length, "shaders.hlsl", IntPtr.Zero, IntPtr.Zero, entry, target,
            OPTIMIZATION_LEVEL3, 0, out code, out errors);
        if (result < 0) throw new Exception(entry + ": " + (errors == null ? result.ToString("x") : System.Text.Encoding.ASCII.GetString(Bytes(errors))));
        return Bytes(code);
    }
}
'@
New-Item -Force -ItemType Directory $results | Out-Null
$text = [IO.File]::ReadAllBytes($source)
# The two lists are those of the build.rs of gpui_renderer_d3d11.
foreach ($module in 'quad', 'opaque_quad', 'shadow', 'path_tile', 'underline', 'monochrome_sprite', 'subpixel_sprite', 'polychrome_sprite') {
    foreach ($stage in ('vertex', 'vs'), ('fragment', 'ps')) {
        $code = [Shader]::Compile($text, "${module}_$($stage[0])", "$($stage[1])_4_1")
        [IO.File]::WriteAllBytes("$results\${module}_$($stage[1]).cso", $code)
        "${module}_$($stage[1]).cso $($code.Length)"
    }
}
