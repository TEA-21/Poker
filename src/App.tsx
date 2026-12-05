import React, { useCallback, useState } from "react";
import { LobbyScreen } from "./components/LobbyScreen";
import { TableScreen } from "./components/TableScreen";
import {
  loadSavedSession,
  persistSession,
  usePokerSocket
} from "./hooks/usePokerSocket";
import { SavedSession } from "./types";

export const App: React.FC = () => {
  const [savedSession, setSavedSession] = useState<SavedSession | null>(() => loadSavedSession());
  const [activeSession, setActiveSession] = useState<SavedSession | null>(() => loadSavedSession());

  const handleInvalidSession = useCallback(() => {
    persistSession(null);
    setSavedSession(null);
    setActiveSession(null);
  }, []);

  const { roomState, connected, errorMsg, noticeMsg, sendMessage } = usePokerSocket(
    activeSession,
    handleInvalidSession
  );

  const handleEnterRoom = (session: SavedSession) => {
    persistSession(session);
    setSavedSession(session);
    setActiveSession(session);
  };

  const handleLeave = () => {
    sendMessage({ type: "leave" });
    persistSession(null);
    setSavedSession(null);
    setActiveSession(null);
  };

  if (!activeSession) {
    return (
      <LobbyScreen
        savedSession={savedSession}
        onResumeSession={() => setActiveSession(savedSession)}
        onDiscardSession={() => {
          persistSession(null);
          setSavedSession(null);
        }}
        onEnterRoom={handleEnterRoom}
      />
    );
  }

  if (!roomState) {
    return (
      <main className="connecting-screen">
        <div className="connecting-box">
          <h2>Joining room {activeSession.room_code}...</h2>
          {errorMsg && (
            <div className="form-error" role="alert">
              {errorMsg}
            </div>
          )}
          <button
            type="button"
            className="btn btn-ghost"
            onClick={() => setActiveSession(null)}
          >
            Back to Lobby
          </button>
        </div>
      </main>
    );
  }

  return (
    <TableScreen
      roomState={roomState}
      connected={connected}
      errorMsg={errorMsg}
      noticeMsg={noticeMsg}
      sendMessage={sendMessage}
      onLeave={handleLeave}
    />
  );
};

export default App;
