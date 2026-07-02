# Kill Adam GURU launcher and bot processes so you can do a clean restart.
# Run: powershell -ExecutionPolicy Bypass -File kill_bots.ps1

$killed = 0
Get-CimInstance Win32_Process -Filter "name = 'python.exe'" | ForEach-Object {
    $cmd = $_.CommandLine
    if ($cmd -match "launch_bots\.py" -or $cmd -match "adam\.py" -or $cmd -match "bella\.py") {
        Write-Host "Killing PID $($_.ProcessId): $($cmd.Substring(0, [Math]::Min(80, $cmd.Length)))..."
        Stop-Process -Id $_.ProcessId -Force -ErrorAction SilentlyContinue
        $killed++
    }
}
if ($killed -eq 0) {
    Write-Host "No Adam GURU / launch_bots / bella processes found."
} else {
    Write-Host "Done. Killed $killed process(es). Start fresh with: python launch_bots.py"
}
