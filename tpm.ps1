New-Item -ItemType Directory -Force data/litellm | Out-Null
$gatewayEnv = 'data/litellm/.env'
function New-GatewaySecret { [guid]::NewGuid().ToString('N') }

if (-not (Test-Path $gatewayEnv)) {
    @(
        'LITELLM_BIND=127.0.0.1:'
        "LITELLM_MASTER_KEY=sk-$(New-GatewaySecret)"
        "LITELLM_SALT_KEY=sk-$(New-GatewaySecret)"
        "POSTGRES_PASSWORD=$(New-GatewaySecret)"
    ) | Set-Content -Encoding ascii $gatewayEnv
}

$composeArgs = @('--env-file', $gatewayEnv, '-f', 'docker-compose.yml', '-f', 'docker-compose.litellm.yml')
docker compose @composeArgs up -d litellm