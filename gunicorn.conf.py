import os


# =========================================================
# GEOREASON GUNICORN PRODUCTION CONFIGURATION
# =========================================================

# ---------------------------------------------------------
# SERVER BINDING
# ---------------------------------------------------------

bind = f"0.0.0.0:{os.getenv('PORT', '10000')}"


# ---------------------------------------------------------
# WORKER CONFIGURATION
# ---------------------------------------------------------

workers = 1

worker_class = "gthread"

threads = 2


# ---------------------------------------------------------
# TIMEOUT CONFIGURATION
# ---------------------------------------------------------

timeout = 180

graceful_timeout = 30

keepalive = 5


# ---------------------------------------------------------
# APPLICATION LOADING
# ---------------------------------------------------------

preload_app = False

reload = False


# ---------------------------------------------------------
# LOGGING
# ---------------------------------------------------------

accesslog = "-"

errorlog = "-"

loglevel = "info"

capture_output = True


# ---------------------------------------------------------
# PROCESS IDENTIFICATION
# ---------------------------------------------------------

proc_name = "georeason"


# ---------------------------------------------------------
# SERVER LIFECYCLE
# ---------------------------------------------------------

def on_starting(server):

    server.log.info(
        "Starting GeoReason production server."
    )


def when_ready(server):

    server.log.info(
        "GeoReason Gunicorn server is ready."
    )


def worker_exit(server, worker):

    server.log.info(
        "GeoReason worker exited. PID=%s",
        worker.pid
    )
