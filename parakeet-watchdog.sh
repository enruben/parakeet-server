#!/usr/bin/env bash
# parakeet-watchdog.sh
#
# Detecta el runaway/cuelgue nativo de parakeet-server (un core clavado ESTANDO
# idle, RSS creciendo) descrito en POSTMORTEM-streaming-oN2.md y recaído el
# 2026-07-01: un hilo de una sesión de streaming quedó girando ~41 h al 91 % de
# un core, acaparando el lock global de inferencia y dejando el streaming ~8x
# más lento que tiempo real (las conexiones nuevas se cerraban sin emitir texto).
#
# Al detectarlo: (1) vuelca un backtrace gdb del proceso a un log (la evidencia
# para arreglar el cuelgue de raíz / reportarlo upstream), y (2) reinicia
# parakeet.service para restaurar el servicio.
#
# GUARDIA anti-falsos-positivos: solo cuenta como runaway si la CPU está clavada
# Y NO hay ninguna conexión de cliente ESTABLISHED al :8000 (una dictado real
# mantiene su WebSocket abierto, así que nunca se reinicia a media dictado).
set -uo pipefail
export PATH=/usr/local/bin:/usr/bin:/bin

CONTAINER=${PARAKEET_WD_CONTAINER:-parakeet-server}
SERVICE=${PARAKEET_WD_SERVICE:-parakeet.service}
INTERVAL=${PARAKEET_WD_INTERVAL:-30}      # segundos entre muestras
THRESHOLD=${PARAKEET_WD_THRESHOLD:-80}    # % de UN core (utime+stime) para dar strike
STRIKES=${PARAKEET_WD_STRIKES:-4}         # muestras consecutivas -> ventana ~INTERVAL*STRIKES s
COOLDOWN=${PARAKEET_WD_COOLDOWN:-120}     # segundos de espera tras reiniciar
PORTHEX=${PARAKEET_WD_PORTHEX:-1F40}      # 8000 en hex (para /proc/net/tcp)
LOGDIR=${PARAKEET_WD_LOGDIR:-$HOME/.local/state/parakeet-watchdog}
CLK=$(getconf CLK_TCK 2>/dev/null || echo 100)

mkdir -p "$LOGDIR"
LOG="$LOGDIR/watchdog.log"

log(){ printf '%s %s\n' "$(date '+%F %T')" "$*" >> "$LOG"; }

# utime+stime (ticks) del proceso; robusto ante espacios en el nombre (comm).
cpu_ticks(){
  local stat rest; local -a f
  stat=$(cat "/proc/$1/stat" 2>/dev/null) || return 1
  rest=${stat#*") "}          # descarta "PID (comm) "; rest empieza en el campo 3 (state)
  read -ra f <<< "$rest"
  # campo14=utime -> rest[11], campo15=stime -> rest[12] (0-indexado desde el campo 3)
  [ -n "${f[11]:-}" ] && [ -n "${f[12]:-}" ] || return 1
  echo $(( f[11] + f[12] ))
}

# Nº de conexiones ENTRANTES ESTABLISHED (st=01) al puerto local del servidor,
# leídas del netns del contenedor vía /proc/<pid>/net/tcp{,6}. Excluye LISTEN.
established_conns(){
  awk -v p="$PORTHEX" 'NR>1{split($2,a,":"); if(a[2]==p && $4=="01") c++} END{print c+0}' \
    "/proc/$1/net/tcp" "/proc/$1/net/tcp6" 2>/dev/null
}

capture_backtrace(){ # $1=hostpid
  local out="$LOGDIR/backtrace-$(date '+%Y%m%d-%H%M%S').txt"
  log "capturando backtrace de PID $1 -> $out"
  {
    echo "# parakeet-server backtrace $(date '+%F %T')  hostpid=$1"
    echo "# --- /proc/$1/status (RSS/threads) ---"
    grep -E 'VmRSS|VmHWM|Threads' "/proc/$1/status" 2>/dev/null
    echo "# --- hilos por CPU (ps dentro del contenedor) ---"
    podman exec "$CONTAINER" sh -c 'ps -eLo tid,pcpu,stat,time --sort=-pcpu 2>/dev/null | head -10' 2>/dev/null \
      || echo "(ps no disponible en el contenedor)"
    echo "# --- gdb thread apply all bt (host, sysroot=/proc/$1/root) ---"
    timeout 90 gdb -p "$1" -batch \
      -ex "set debuginfod enabled off" \
      -ex "set sysroot /proc/$1/root" \
      -ex "set pagination off" \
      -ex "thread apply all bt" \
      -ex "detach" -ex "quit" 2>&1
  } > "$out" 2>&1
  log "backtrace guardado ($(wc -l < "$out" 2>/dev/null || echo 0) líneas)"
}

log "watchdog arrancado (interval=${INTERVAL}s threshold=${THRESHOLD}%core strikes=${STRIKES} ventana~$((INTERVAL*STRIKES))s)"
strikes=0; prev_pid=""; prev_ticks=""
while :; do
  sleep "$INTERVAL"

  hostpid=$(podman inspect "$CONTAINER" --format '{{.State.Pid}}' 2>/dev/null)
  if [ -z "$hostpid" ] || [ "$hostpid" = "0" ]; then
    strikes=0; prev_pid=""; prev_ticks=""; continue          # contenedor caído/reiniciando
  fi

  now_ticks=$(cpu_ticks "$hostpid") || { strikes=0; prev_pid=""; prev_ticks=""; continue; }
  if [ "$hostpid" != "$prev_pid" ] || [ -z "$prev_ticks" ]; then
    prev_pid="$hostpid"; prev_ticks="$now_ticks"; strikes=0; continue   # primera muestra tras (re)arranque
  fi

  d=$(( now_ticks - prev_ticks )); prev_ticks="$now_ticks"
  pct=$(( d * 100 / (CLK * INTERVAL) ))                      # % de un core en la ventana

  if [ "$pct" -ge "$THRESHOLD" ]; then
    conns=$(established_conns "$hostpid"); conns=${conns:-0}
    if [ "$conns" -gt 0 ]; then
      # CPU alta pero hay cliente conectado -> trabajo legítimo (dictado/batch).
      if [ "$strikes" -ne 0 ]; then log "CPU ${pct}%core pero ${conns} conexión(es) activa(s) -> legítimo, reset"; fi
      strikes=0
    else
      strikes=$(( strikes + 1 ))
      log "CPU ${pct}%core sin conexiones activas (strike ${strikes}/${STRIKES}, pid=$hostpid)"
      if [ "$strikes" -ge "$STRIKES" ]; then
        log "RUNAWAY detectado (${pct}%core sostenido ~$((INTERVAL*STRIKES))s, idle). Capturando y reiniciando."
        capture_backtrace "$hostpid"
        if systemctl --user restart "$SERVICE"; then log "parakeet.service reiniciado"; else log "ERROR al reiniciar parakeet.service"; fi
        strikes=0; prev_pid=""; prev_ticks=""
        sleep "$COOLDOWN"
      fi
    fi
  else
    if [ "$strikes" -ne 0 ]; then log "CPU ${pct}%core normal -> reset strikes"; fi
    strikes=0
  fi
done
