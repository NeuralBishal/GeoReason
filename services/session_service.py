import secrets
import time

from threading import RLock
from collections import OrderedDict


# =========================================================
# TEMPORARY ANALYSIS SESSION MANAGEMENT
# =========================================================

class AnalysisSessionService:

    def __init__(

        self,

        max_sessions=20,

        expiry_seconds=1800

    ):

        self.max_sessions = max_sessions

        self.expiry_seconds = expiry_seconds

        self.sessions = OrderedDict()

        self.lock = RLock()

    # =====================================================
    # REMOVE EXPIRED SESSIONS
    # =====================================================

    def cleanup(self):

        with self.lock:

            current_time = time.monotonic()

            expired = [

                session_id

                for session_id, data in self.sessions.items()

                if current_time >= data["expires_at"]

            ]

            for session_id in expired:

                self.sessions.pop(
                    session_id,
                    None
                )

    # =====================================================
    # CREATE NEW ANALYSIS SESSION
    # =====================================================

    def create(

        self,

        owner_id,

        before,

        after,

        evidence,

        result

    ):

        with self.lock:

            self.cleanup()

            while len(self.sessions) >= self.max_sessions:

                self.sessions.popitem(last=False)

            analysis_id = secrets.token_hex(16)

            self.sessions[analysis_id] = {

                "owner_id": owner_id,

                "before": before,

                "after": after,

                "evidence": evidence,

                "result": result,

                "history": [],

                "caption": None,

                "expires_at": (
                    time.monotonic()
                    + self.expiry_seconds
                )

            }

            return analysis_id

    # =====================================================
    # RETRIEVE ANALYSIS SESSION
    # =====================================================

    def get(self, analysis_id, owner_id):

        with self.lock:

            self.cleanup()

            data = self.sessions.get(
                analysis_id
            )

            if data is None:

                return None

            if data["owner_id"] != owner_id:

                return None

            self.sessions.move_to_end(
                analysis_id
            )

            return data

    # =====================================================
    # SAVE CONVERSATION HISTORY
    # =====================================================

    def add_message(

        self,

        analysis_id,

        owner_id,

        question,

        answer

    ):

        with self.lock:

            data = self.get(
                analysis_id,
                owner_id
            )

            if data is None:

                return False

            data["history"].append({

                "question": question,

                "answer": answer

            })

            # Retain the latest 20 exchanges.

            data["history"] = data["history"][-20:]

            return True

    # =====================================================
    # DELETE ANALYSIS SESSION
    # =====================================================

    def delete(self, analysis_id, owner_id):

        with self.lock:

            data = self.get(

                analysis_id,

                owner_id

            )

            if data is None:

                return False

            self.sessions.pop(
                analysis_id,
                None
            )

            return True

            # =====================================================
    # STORE GENERATED AI CAPTION
    # =====================================================

    def save_caption(self, analysis_id, owner_id, caption):

        with self.lock:

            self.cleanup()

            data = self.sessions.get(analysis_id)

            if data is None:
                return False

            if data["owner_id"] != owner_id:
                return False

            data["caption"] = caption

            self.sessions.move_to_end(analysis_id)

            return True