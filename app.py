#!/usr/bin/env python3
"""DhanyaDrishti AI — local web interface (Phase 6.7.3).

A thin Flask layer over the frozen Phase 6.7.2 pipeline. It never recomputes
measurements: it runs the pipeline, stores the batch on disk and displays what
the pipeline produced.

Run locally:
    python app.py                 # http://127.0.0.1:5000
    python app.py --port 8000
    python app.py --store-root artifacts/batches
"""

from __future__ import annotations

import argparse
import os
import tempfile
from pathlib import Path

# Headless matplotlib before any import that could pull it in.
os.environ.setdefault("MPLCONFIGDIR", tempfile.gettempdir())

from flask import (
    Flask,
    abort,
    flash,
    jsonify,
    redirect,
    render_template,
    request,
    send_file,
    url_for,
)

from src.batch_manager.store import BatchStoreError
from src.ui.service import (
    DEFAULT_STORE_ROOT,
    GOVERNANCE_BANNER,
    AnalysisService,
    AnalysisServiceError,
)


def create_app(service: AnalysisService | None = None) -> Flask:
    """Build the Flask application (factory keeps tests isolated)."""
    app = Flask(__name__)
    app.config["MAX_CONTENT_LENGTH"] = 24 * 1024 * 1024
    app.secret_key = os.environ.get("DHANYA_SECRET_KEY", "dhanyadrishti-local-dev")

    svc = service or AnalysisService()
    app.extensions["analysis_service"] = svc

    @app.context_processor
    def inject_globals():
        return {
            "governance_banner": GOVERNANCE_BANNER,
            "store_root": str(svc.store.root),
        }

    @app.template_filter("num")
    def _num(value, digits: int = 2) -> str:
        if value is None or value == "":
            return "—"
        try:
            return f"{float(value):.{digits}f}"
        except (TypeError, ValueError):
            return str(value)

    # ------------------------------------------------------------------ views
    @app.get("/")
    def index():
        return render_template(
            "index.html",
            summaries=svc.list_batches(),
            max_upload_mb=app.config["MAX_CONTENT_LENGTH"] // (1024 * 1024),
        )

    @app.post("/analyze")
    def analyze():
        upload = request.files.get("image")
        if upload is None or not getattr(upload, "filename", ""):
            flash("Select a rice batch photograph to analyse.", "error")
            return redirect(url_for("index"), code=303)

        raw_diameter = (request.form.get("reference_diameter_mm") or "").strip()
        reference = None
        if raw_diameter:
            try:
                reference = float(raw_diameter)
            except ValueError:
                flash("Reference diameter must be a number in millimetres.", "error")
                return redirect(url_for("index"), code=303)

        requested_id = (request.form.get("batch_id") or "").strip() or None
        try:
            result = svc.analyze_upload(
                upload, reference_diameter_mm=reference, batch_id=requested_id
            )
        except AnalysisServiceError as exc:
            flash(str(exc), "error")
            return redirect(url_for("index"), code=303)
        except Exception as exc:  # noqa: BLE001 - surfaced to the operator verbatim
            flash(f"Pipeline execution failed: {exc}", "error")
            return redirect(url_for("index"), code=303)

        flash(f"Batch {result['batch_id']} analysed successfully.", "success")
        return redirect(url_for("batch_detail", batch_id=result["batch_id"]), code=303)

    @app.get("/batch/<batch_id>")
    def batch_detail(batch_id: str):
        try:
            detail = svc.batch_detail(batch_id)
        except BatchStoreError:
            abort(404)
        return render_template("batch_detail.html", detail=detail)

    @app.get("/compare")
    def compare():
        summaries = svc.list_batches()
        selected = [b for b in request.args.getlist("ids") if b]
        result = None
        error = None
        if selected:
            result = svc.compare(selected)
            if result.comparison_status != "COMPARABLE":
                error = " ".join(result.blocking_reasons) or "Batches are not comparable."
        return render_template(
            "compare.html",
            summaries=summaries,
            selected=selected,
            result=result,
            error=error,
        )

    @app.get("/artifact/<batch_id>/<path:relative_path>")
    def artifact(batch_id: str, relative_path: str):
        try:
            path = svc.artifact_file(batch_id, relative_path)
        except (BatchStoreError, AnalysisServiceError):
            abort(404)
        return send_file(path, as_attachment=path.suffix.lower() in {".csv", ".json", ".pdf", ".md"})

    @app.get("/health")
    def health():
        return jsonify({"status": "ok", "batches": len(svc.list_batches())})

    # -------------------------------------------------------------------- API
    @app.get("/api/batches")
    def api_batches():
        return jsonify([summary.to_dict() for summary in svc.list_batches()])

    @app.get("/api/batch/<batch_id>")
    def api_batch(batch_id: str):
        try:
            return jsonify(svc.batch_detail(batch_id))
        except BatchStoreError:
            return jsonify({"error": "batch not found", "batch_id": batch_id}), 404

    @app.get("/api/compare")
    def api_compare():
        ids = request.args.getlist("ids")
        if len(ids) < 2:
            return jsonify({"error": "supply at least two 'ids' parameters"}), 400
        return jsonify(svc.compare(ids).to_dict())

    # ----------------------------------------------------------------- errors
    @app.errorhandler(404)
    def not_found(_error):
        return render_template("error.html", code=404, message="That page or batch does not exist."), 404

    @app.errorhandler(413)
    def too_large(_error):
        limit = app.config["MAX_CONTENT_LENGTH"] // (1024 * 1024)
        return render_template("error.html", code=413, message=f"Upload exceeds the {limit} MiB limit."), 413

    @app.errorhandler(500)
    def server_error(_error):
        return render_template("error.html", code=500, message="The analysis service encountered an unexpected error."), 500

    return app


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="DhanyaDrishti AI local web interface")
    parser.add_argument("--host", default="127.0.0.1")
    parser.add_argument("--port", type=int, default=5000)
    parser.add_argument("--store-root", default=str(DEFAULT_STORE_ROOT))
    parser.add_argument("--config", default=None, help="Optional pipeline YAML config")
    parser.add_argument("--debug", action="store_true")
    return parser.parse_args()


def main() -> int:
    args = parse_args()
    service = AnalysisService(store_root=Path(args.store_root), config_path=args.config)
    app = create_app(service)
    print("=" * 74)
    print(" DhanyaDrishti AI - local batch analysis interface")
    print(f" Batch store: {service.store.root}")
    print(f" Listening:   http://{args.host}:{args.port}")
    print("=" * 74)
    app.run(host=args.host, port=args.port, debug=args.debug, threaded=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
