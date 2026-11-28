export function connectGatewayWebSocket(onMessage, onStatusChange) {
  let ws = null
  let closedByUser = false
  let retryTimer = null

  const connect = () => {
    const proto = window.location.protocol === 'https:' ? 'wss:' : 'ws:'
    const url = `${proto}//${window.location.host}/ws/events`
    ws = new WebSocket(url)

    ws.onopen = () => {
      onStatusChange?.(true)
    }

    ws.onmessage = (evt) => {
      try {
        const parsed = JSON.parse(evt.data)
        onMessage?.(parsed)
      } catch {
        // ignore malformed frame
      }
    }

    ws.onclose = () => {
      onStatusChange?.(false)
      if (!closedByUser) {
        retryTimer = setTimeout(connect, 2500)
      }
    }

    ws.onerror = () => {
      ws.close()
    }
  }

  connect()

  return () => {
    closedByUser = true
    if (retryTimer) clearTimeout(retryTimer)
    if (ws) ws.close()
  }
}
