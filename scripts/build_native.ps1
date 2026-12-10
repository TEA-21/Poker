$ErrorActionPreference = "Stop"

$RepoRoot = Split-Path -Parent $PSScriptRoot
$NativeDir = Join-Path $RepoRoot "server\bot\native"
$SrcFile = Join-Path $NativeDir "dcfr_addon.cc"
$OutFile = Join-Path $NativeDir "dcfr_addon.win32-x64.node"
$BuildDir = Join-Path $RepoRoot ".train_work\build_native"

# 1. Discover VS 2022 vcvars64.bat via vswhere.exe, with known fallback path
$vcvarsPath = $null
$vswhere = "${env:ProgramFiles(x86)}\Microsoft Visual Studio\Installer\vswhere.exe"
if (Test-Path $vswhere) {
    $vsInstall = & $vswhere -latest -products * -requires Microsoft.VisualStudio.Component.VC.Tools.x86.x64 -property installationPath 2>$null
    if ($vsInstall) {
        $candidate = Join-Path $vsInstall "VC\Auxiliary\Build\vcvars64.bat"
        if (Test-Path $candidate) { $vcvarsPath = $candidate }
    }
}
if (-not $vcvarsPath) {
    $fallback = "D:\Visual Studio 2022\Propeties\VC\Auxiliary\Build\vcvars64.bat"
    if (Test-Path $fallback) { $vcvarsPath = $fallback }
}
if (-not $vcvarsPath) {
    throw "Could not locate Visual Studio vcvars64.bat"
}

# 2. Locate node_api.h and x64\node.lib for the active Node.js version
$nodeVer = (node -p "process.versions.node").Trim()
if ($LASTEXITCODE -ne 0 -or -not $nodeVer) {
    throw "Failed to query Node.js version"
}

$nodeGypCache = Join-Path $env:LOCALAPPDATA "node-gyp\Cache\$nodeVer"
$nodeInc = Join-Path $nodeGypCache "include\node"
$nodeLib = Join-Path $nodeGypCache "x64\node.lib"

if (-not ((Test-Path (Join-Path $nodeInc "node_api.h")) -and (Test-Path $nodeLib))) {
    $fallbackHeaders = Join-Path $RepoRoot ".train_work\node-headers\$nodeVer"
    $nodeInc = Join-Path $fallbackHeaders "include\node"
    $nodeLib = Join-Path $fallbackHeaders "x64\node.lib"
    if (-not ((Test-Path (Join-Path $nodeInc "node_api.h")) -and (Test-Path $nodeLib))) {
        New-Item -ItemType Directory -Force -Path $nodeInc | Out-Null
        New-Item -ItemType Directory -Force -Path (Split-Path $nodeLib -Parent) | Out-Null
        $headersUrl = "https://nodejs.org/dist/v$nodeVer/node-v$nodeVer-headers.tar.gz"
        $libUrl = "https://nodejs.org/dist/v$nodeVer/win-x64/node.lib"
        $tarPath = Join-Path $fallbackHeaders "headers.tar.gz"
        Write-Host "Downloading Node v$nodeVer headers into .train_work\node-headers ..."
        Invoke-WebRequest -Uri $headersUrl -OutFile $tarPath
        tar -xzf $tarPath -C $fallbackHeaders --strip-components=1
        Remove-Item -Force $tarPath
        Invoke-WebRequest -Uri $libUrl -OutFile $nodeLib
    }
}

if (-not (Test-Path (Join-Path $nodeInc "node_api.h"))) {
    throw "node_api.h not found at $nodeInc"
}
if (-not (Test-Path $nodeLib)) {
    throw "node.lib not found at $nodeLib"
}

# 3. Compile dcfr_addon.cc in a single cmd.exe call so vcvars64 environment stays active
New-Item -ItemType Directory -Force -Path $BuildDir | Out-Null
$objOut = Join-Path $BuildDir "dcfr_addon.obj"
$impLib = Join-Path $BuildDir "dcfr_addon.lib"

$clCmd = "call `"$vcvarsPath`" >nul && cl.exe /nologo /O2 /Ob2 /Oi /Ot /arch:AVX2 /std:c++17 /EHsc /MD /LD /DNODE_GYP_MODULE_NAME=dcfr_addon /I`"$nodeInc`" `"$SrcFile`" /Fo`"$objOut`" /link `"$nodeLib`" /OUT:`"$OutFile`" /IMPLIB:`"$impLib`""
Write-Host "Compiling dcfr_addon.win32-x64.node ..."
cmd.exe /c $clCmd
if ($LASTEXITCODE -ne 0) {
    throw "MSVC compilation failed with exit code $LASTEXITCODE"
}

# 4. Clean up intermediate build artifacts
Remove-Item -Recurse -Force $BuildDir -ErrorAction SilentlyContinue
Write-Host "Built $OutFile"
