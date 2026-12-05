import { useCallback, useEffect, useRef, useState } from "react";
import { RoomStateMessage, SavedSession } from "../types";

const SESSION_KEY = "poker_arena_session_v1";

export function loadSavedSession(): SavedSession | null {
  try {
    const raw = localStorage.getItem(SESSION_KEY);
    return raw ? (JSON.parse(raw) as SavedSession) : null;
  } catch {
    return null;
  }
}

export function persistSession(session: SavedSession | null): void {
  if (!session) {
    localStorage.removeItem(SESSION_KEY);
    return;
  }
  localStorage.setItem(SESSION_KEY, JSON.stringify(session));
}

function resolveWsBaseUrl(): string {
  const envBase = import.meta.env.VITE_WS_URL as string | undefined;
  if (envBase) {
    return envBase.replace(/\/$/, "");
  }
  const proto = window.location.protocol === "https:" ? "wss" : "ws";
  return `${proto}://${window.location.host}`;
}

export function usePokerSocket(session: SavedSession | null, onInvalidSession: () => void) {
  const [roomState, setRoomState] = useState<RoomStateMessage | null>(null);
  const [connected, setConnected] = useState(false);
  const [errorMsg, setErrorMsg] = useState<string | null>(null);
  const [noticeMsg, setNoticeMsg] = useState<string | null>(null);

  const wsRef = useRef<WebSocket | null>(null);
  const reconnectTimer = useRef<number | null>(null);
  const closedIntentionally = useRef(false);

  const sendMessage = useCallback((payload: Record<string, unknown>) => {
    const ws = wsRef.current;
    if (ws && ws.readyState === WebSocket.OPEN) {
      ws.send(JSON.stringify(payload));
    }
  }, []);

  useEffect(() => {
    if (!session) {
      setRoomState(null);
      setConnected(false);
      return;
    }

    closedIntentionally.current = false;

    const connect = () => {
      const url = `${resolveWsBaseUrl()}/ws/${encodeURIComponent(session.room_code)}?token=${encodeURIComponent(session.token)}`;
      const ws = new WebSocket(url);
      wsRef.current = ws;

      ws.onopen = () => {
        setConnected(true);
        setErrorMsg(null);
      };

      ws.onmessage = (event) => {
        try {
          const data = JSON.parse(event.data);
          if (data.type === "state") {
            setRoomState(data as RoomStateMessage);
            if (data.notice) {
              setNoticeMsg(data.notice);
            }
          } else if (data.type === "error") {
            setErrorMsg(data.message || "Action failed.");
          }
        } catch {
          setErrorMsg("Received malformed server update.");
        }
      };

      ws.onclose = (ev) => {
        setConnected(false);
        if (ev.code === 4401 || ev.code === 4404) {
          closedIntentionally.current = true;
          onInvalidSession();
          return;
        }
        if (!closedIntentionally.current) {
          reconnectTimer.current = window.setTimeout(connect, 1500);
        }
      };
    };

    connect();

    return () => {
      closedIntentionally.current = true;
      if (reconnectTimer.current !== null) {
        clearTimeout(reconnectTimer.current);
      }
      wsRef.current?.close();
      wsRef.current = null;
    };
  }, [session, onInvalidSession]);

  useEffect(() => {
    if (!errorMsg) return;
    const t = window.setTimeout(() => setErrorMsg(null), 3500);
    return () => clearTimeout(t);
  }, [errorMsg]);

  useEffect(() => {
    if (!noticeMsg) return;
    const t = window.setTimeout(() => setNoticeMsg(null), 3000);
    return () => clearTimeout(t);
  }, [noticeMsg]);

  return {
    roomState,
    connected,
    errorMsg,
    noticeMsg,
    sendMessage
  };
}
