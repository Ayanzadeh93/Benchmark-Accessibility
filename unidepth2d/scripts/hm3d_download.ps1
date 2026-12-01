# Download HM3D v0.2 textured meshes (GLB) to Z:/Datasets/HM3D.  RUN THIS YOURSELF - it uses YOUR
# Matterport API token (Claude never handles the token).
#
# 1. Apply for access: https://matterport.com/habitat-matterport-3d-research-dataset
#    (accept the Matterport academic terms). Approval e-mail gives an API Token ID + Secret.
# 2. In this PowerShell window:   $env:MP_TOKEN_ID = '...';  $env:MP_TOKEN_SECRET = '...'
# 3. .\scripts\hm3d_download.ps1                 (minival first as a smoke test, then val + train)
#
# URLs follow habitat-sim's datasets_download pattern; if the approval e-mail lists different links,
# use those instead. Each archive's size is printed before download and the script stops if it would
# not fit on Z: with 30 GB to spare.
param([string[]]$Splits = @('minival', 'val', 'train'), [string]$Root = 'Z:/Datasets/HM3D')

if (-not $env:MP_TOKEN_ID -or -not $env:MP_TOKEN_SECRET) { throw 'Set $env:MP_TOKEN_ID and $env:MP_TOKEN_SECRET first.' }
New-Item -ItemType Directory -Force $Root | Out-Null
$auth = "$($env:MP_TOKEN_ID):$($env:MP_TOKEN_SECRET)"
foreach ($s in $Splits) {
    $name = "hm3d-$s-glb-v0.2.tar"
    $url = "https://api.matterport.com/resources/habitat/$name"
    $dst = Join-Path $Root $name
    $hdr = curl.exe -sIL -u $auth $url
    $len = ($hdr | Select-String -Pattern '^content-length:\s*(\d+)' -AllMatches | Select-Object -Last 1).Matches.Groups[1].Value
    $freeGB = [math]::Round((Get-PSDrive Z).Free / 1GB, 1)
    $sizeGB = if ($len) { [math]::Round([double]$len / 1GB, 1) } else { -1 }
    Write-Host "$name : $sizeGB GB (free on Z: $freeGB GB)"
    if ($sizeGB -gt 0 -and ($sizeGB * 2 + 30) -gt $freeGB) { throw "Not enough space for $name (needs ~2x for tar + extract)." }
    curl.exe -L -C - -u $auth -o $dst $url
    if ($LASTEXITCODE -ne 0) { throw "download failed: $name" }
    $out = Join-Path $Root $s
    New-Item -ItemType Directory -Force $out | Out-Null
    tar -xf $dst -C $out
    if ($LASTEXITCODE -eq 0) { Remove-Item $dst -Confirm:$false }
    Write-Host "extracted $s -> $out"
}
Write-Host 'HM3D download done. Tell Claude: "HM3D is on Z:".'
