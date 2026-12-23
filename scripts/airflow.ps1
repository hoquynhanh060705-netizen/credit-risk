param(
    [Parameter(Mandatory=$true)]
    [ValidateSet('start','stop','smoke','scoring','evaluation','logs','test')]
    [string]$Action,
    [int]$Week = 73,
    [switch]$ReleaseOutcome,
    [switch]$Wait
)
$ErrorActionPreference = 'Stop'
$taskRoot = Split-Path -Parent $PSScriptRoot
$taskDockerCommand = Get-Command docker -ErrorAction SilentlyContinue
$taskDocker = if ($taskDockerCommand) { $taskDockerCommand.Source } else { Join-Path $env:LOCALAPPDATA 'Programs\DockerDesktop\resources\bin\docker.exe' }
if (-not (Test-Path -LiteralPath $taskDocker)) { throw 'Docker CLI not found. Start Docker Desktop and open a fresh terminal.' }
$env:PATH = "$(Split-Path -Parent $taskDocker);$env:PATH"
$taskCompose = Join-Path $taskRoot 'airflow\docker-compose.yml'
$taskArgs = @('compose','-f',$taskCompose)
switch ($Action) {
    'start' { $taskArgs += @('up','-d','--build','--wait','--wait-timeout','180') }
    'stop' { $taskArgs += @('stop') }
    'smoke' { $taskArgs += @('exec','-T','airflow','python','/opt/credit-risk/airflow/smoke.py') }
    'logs' { $taskArgs += @('logs','--tail','80','airflow') }
    'test' { $taskArgs += @('exec','-T','airflow','python','-m','pytest','airflow/tests','-q') }
    { $_ -in 'scoring','evaluation' } {
        $taskArgs += @('exec','-T','airflow','python','/opt/credit-risk/airflow/control.py',$Action,'--week',"$Week")
        if ($ReleaseOutcome) { $taskArgs += '--release-outcome' }
        if ($Wait) { $taskArgs += '--wait' }
    }
}
& $taskDocker @taskArgs
if ($LASTEXITCODE -ne 0) { throw "Docker/Airflow command failed (exit $LASTEXITCODE)" }
