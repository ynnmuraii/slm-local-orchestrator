<# 
.SYNOPSIS
Launches the terminal multi-agent loop on Windows.

.DESCRIPTION
Starts one dashboard window, one orchestrator window, and one specialist window
per configured agent.  The script assumes llama-server is already running and
serving an OpenAI-compatible endpoint on the selected port.

.EXAMPLE
.\run-agent-loop.ps1 -Mode iterative -Port 8080

.EXAMPLE
.\run-agent-loop.ps1 -Mode team -Agents athena,hephaestus,apollo,hermes -Port 8080
#>

[CmdletBinding()]
param(
    [ValidateSet("iterative", "team")]
    [string]$Mode = "iterative",

    [int]$Port = 8080,

    [string[]]$Agents = @("athena", "hephaestus", "apollo", "hermes"),

    [string]$ReviewAgent = "apollo",

    [double]$TaskTimeout = 1800,

    [switch]$NoDashboard,

    [switch]$NoServerCheck,

    [switch]$UseWindowsTerminal,

    [switch]$DryRun
)

Set-StrictMode -Version Latest
$ErrorActionPreference = "Stop"

function Resolve-ProjectRoot {
    <#
    .SYNOPSIS
    Returns the absolute directory that contains this launcher script.
    #>
    if ($PSScriptRoot) {
        return $PSScriptRoot
    }

    return (Get-Location).Path
}

function Resolve-PythonPath {
    <#
    .SYNOPSIS
    Chooses the project virtualenv Python executable.
    #>
    param([string]$ProjectRoot)

    $pythonPath = Join-Path $ProjectRoot ".venv\Scripts\python.exe"
    if (-not (Test-Path -LiteralPath $pythonPath)) {
        throw "Python executable was not found at '$pythonPath'. Create the venv first."
    }

    return $pythonPath
}

function Test-LlamaServer {
    <#
    .SYNOPSIS
    Checks whether llama-server responds on the selected port.
    #>
    param([int]$ServerPort)

    $url = "http://127.0.0.1:$ServerPort/v1/models"
    try {
        $response = Invoke-WebRequest -Uri $url -UseBasicParsing -TimeoutSec 2
        return ($response.StatusCode -ge 200 -and $response.StatusCode -lt 500)
    }
    catch {
        return $false
    }
}

function Join-AgentNames {
    <#
    .SYNOPSIS
    Converts the agent array to the comma-separated format expected by Python.
    #>
    param([string[]]$Names)

    $clean = $Names | Where-Object { $_ -and $_.Trim() } | ForEach-Object { $_.Trim() }
    if (-not $clean -or $clean.Count -eq 0) {
        throw "At least one agent name is required."
    }

    return ($clean -join ",")
}

function New-AgentCommand {
    <#
    .SYNOPSIS
    Builds the Python command that will run in a new terminal window.
    #>
    param(
        [string]$ProjectRoot,
        [string]$PythonPath,
        [string]$ScriptPath,
        [string[]]$Arguments
    )

    $quotedPython = "'" + $PythonPath.Replace("'", "''") + "'"
    $quotedScript = "'" + $ScriptPath.Replace("'", "''") + "'"
    $quotedRoot = "'" + $ProjectRoot.Replace("'", "''") + "'"
    $quotedArgs = $Arguments | ForEach-Object { "'" + $_.Replace("'", "''") + "'" }

    return "Set-Location -LiteralPath $quotedRoot; & $quotedPython $quotedScript $($quotedArgs -join ' ')"
}

function Start-AgentWindow {
    <#
    .SYNOPSIS
    Opens a visible terminal window for a dashboard, orchestrator, or specialist.
    #>
    param(
        [string]$Title,
        [string]$Command,
        [bool]$PreferWindowsTerminal,
        [bool]$PrintOnly
    )

    $encodedCommand = [Convert]::ToBase64String([Text.Encoding]::Unicode.GetBytes($Command))
    $wtTitle = $Title.Replace('"', '\"')
    $wtArguments = "new-tab --title `"$wtTitle`" powershell.exe -NoExit -ExecutionPolicy Bypass -EncodedCommand $encodedCommand"
    $plainPowerShellCommand = "`$Host.UI.RawUI.WindowTitle = '$($Title.Replace("'", "''"))'; $Command"
    $plainPowerShellEncoded = [Convert]::ToBase64String([Text.Encoding]::Unicode.GetBytes($plainPowerShellCommand))

    if ($PrintOnly) {
        Write-Host "[$Title]" -ForegroundColor Cyan
        if ($PreferWindowsTerminal) {
            Write-Host "wt.exe $wtArguments"
        }
        else {
            Write-Host "powershell.exe -NoExit -ExecutionPolicy Bypass -EncodedCommand $plainPowerShellEncoded"
        }
        Write-Host $Command
        Write-Host ""
        return
    }

    $wt = Get-Command wt.exe -ErrorAction SilentlyContinue
    if ($PreferWindowsTerminal -and $wt) {
        Start-Process -FilePath $wt.Source -ArgumentList $wtArguments
        return
    }

    Start-Process -FilePath "powershell.exe" -ArgumentList @(
        "-NoExit",
        "-ExecutionPolicy", "Bypass",
        "-EncodedCommand", $plainPowerShellEncoded
    )
}

$projectRoot = Resolve-ProjectRoot
$demoRoot = Join-Path $projectRoot "demo"
$pythonPath = Resolve-PythonPath -ProjectRoot $projectRoot
$agentList = Join-AgentNames -Names $Agents
$apiUrl = "http://127.0.0.1:$Port/v1/chat/completions"
$serverUrl = "http://127.0.0.1:$Port"

if (-not $NoServerCheck) {
    if (-not (Test-LlamaServer -ServerPort $Port)) {
        Write-Warning "llama-server did not respond on $serverUrl. Start it first, or pass -NoServerCheck."
    }
}

$colors = @{
    athena     = "1;34"
    hephaestus = "1;32"
    apollo     = "1;33"
    hermes     = "1;35"
}

if (-not $NoDashboard) {
    $dashboardScript = Join-Path $demoRoot "agent_loop_dashboard.py"
    $dashboardCommand = New-AgentCommand `
        -ProjectRoot $projectRoot `
        -PythonPath $pythonPath `
        -ScriptPath $dashboardScript `
        -Arguments @("--server-url", $serverUrl, "--agents", $agentList)
    Start-AgentWindow `
        -Title "Agent Dashboard" `
        -Command $dashboardCommand `
        -PreferWindowsTerminal:$UseWindowsTerminal `
        -PrintOnly:$DryRun
}

$orchestratorScript = Join-Path $demoRoot "agent_loop_orchestrator.py"
$orchestratorCommand = New-AgentCommand `
    -ProjectRoot $projectRoot `
    -PythonPath $pythonPath `
    -ScriptPath $orchestratorScript `
    -Arguments @(
        "--mode", $Mode,
        "--agents", $agentList,
        "--review-agent", $ReviewAgent,
        "--task-timeout", ([string]$TaskTimeout),
        "--api-url", $apiUrl
    )
Start-AgentWindow `
    -Title "Agent Orchestrator" `
    -Command $orchestratorCommand `
    -PreferWindowsTerminal:$UseWindowsTerminal `
    -PrintOnly:$DryRun

foreach ($agent in ($agentList -split ",")) {
    $name = $agent.Trim()
    $color = if ($colors.ContainsKey($name)) { $colors[$name] } else { "1;37" }
    $specialistScript = Join-Path $demoRoot "agent_loop_specialist.py"
    $specialistCommand = New-AgentCommand `
        -ProjectRoot $projectRoot `
        -PythonPath $pythonPath `
        -ScriptPath $specialistScript `
        -Arguments @("--name", $name, "--color", $color, "--api-url", $apiUrl)
    Start-AgentWindow `
        -Title "Agent $name" `
        -Command $specialistCommand `
        -PreferWindowsTerminal:$UseWindowsTerminal `
        -PrintOnly:$DryRun
    if (-not $DryRun) {
        Start-Sleep -Milliseconds 150
    }
}

if ($DryRun) {
    Write-Host "Dry run complete. No windows were launched." -ForegroundColor Yellow
}
else {
    Write-Host "Launched agent loop." -ForegroundColor Green
}
Write-Host "Mode: $Mode"
Write-Host "Agents: $agentList"
Write-Host "API: $apiUrl"
