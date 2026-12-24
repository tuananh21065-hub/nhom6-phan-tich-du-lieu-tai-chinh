param(
    [Parameter(Mandatory = $true)]
    [ValidateSet('Live', 'Replay')]
    [string]$Mode
)

$ErrorActionPreference = 'Stop'
$projectDirectory = Split-Path -Parent $PSScriptRoot
$prefix = $Mode.ToLowerInvariant()
$jobName = "Equara $prefix"
$flinkUrl = 'http://127.0.0.1:8081'
$terminalStates = @('FAILED', 'CANCELED', 'FINISHED')

$deadline = (Get-Date).AddSeconds(60)
do {
    $slots = 0
    try {
        $slots = (Invoke-RestMethod -Uri "$flinkUrl/overview" -TimeoutSec 3).'slots-total'
    } catch {
        # The JobManager can be starting while the endpoint is still unavailable.
    }
    if ($slots -gt 0) { break }
    Start-Sleep -Seconds 2
} while ((Get-Date) -lt $deadline)
if ($slots -lt 1) {
    throw 'Flink has no registered worker. Check docker compose ps and docker compose logs taskmanager.'
}

$topics = @('market.raw', 'news.scored', 'market.processed', 'sentiment.processed') |
    ForEach-Object { "$prefix.$_" }
docker compose --project-directory $projectDirectory exec -T redpanda rpk topic create --if-not-exists --partitions 1 --replicas 1 @topics
if ($LASTEXITCODE -ne 0) { throw 'Redpanda topic setup failed.' }

$matchingJobs = (Invoke-RestMethod -Uri "$flinkUrl/jobs/overview" -TimeoutSec 5).jobs |
    Where-Object { $_.name -eq $jobName -and $_.state -notin $terminalStates }
if (!$matchingJobs) {
    docker compose --project-directory $projectDirectory exec -T jobmanager sh -c 'sed s/__MODE__/$1/g /opt/equara/pipeline.sql > /tmp/equara-$1.sql && exec /opt/flink/bin/sql-client.sh embedded -f /tmp/equara-$1.sql' _ $prefix
    if ($LASTEXITCODE -ne 0) { throw 'The Flink SQL client could not submit the job.' }
}

$deadline = (Get-Date).AddSeconds(45)
do {
    $running = (Invoke-RestMethod -Uri "$flinkUrl/jobs/overview" -TimeoutSec 5).jobs |
        Where-Object { $_.name -eq $jobName -and $_.state -eq 'RUNNING' }
    if ($running) {
        $running | Select-Object name, jid, state
        return
    }
    Start-Sleep -Seconds 2
} while ((Get-Date) -lt $deadline)
throw "$jobName did not enter RUNNING. See $flinkUrl for details."
