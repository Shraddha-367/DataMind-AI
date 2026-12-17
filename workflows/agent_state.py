from typing import TypedDict


class AgentState(TypedDict, total=False):

    # ==========================================
    # USER INPUT
    # ==========================================

    question: str

    # ==========================================
    # SUPERVISOR AGENT
    # ==========================================

    route: str
    routing_reason: str

    # ==========================================
    # SQL AGENT
    # ==========================================

    sql_result: str
    database_evidence: list[dict]

    # ==========================================
    # DATA QUALITY AGENT
    # ==========================================

    quality_report: dict
    quality_status: str
    quality_summary: str

    # ==========================================
    # ANALYTICS AGENT
    # ==========================================

    analytics_result: str

    # ==========================================
    # RESEARCH AGENT
    # ==========================================

    research_result: str
    research_evidence: list[dict]

    # ==========================================
    # FORECASTING AGENT
    # ==========================================

    forecasting_result: str
    forecasting_evidence: list[dict]

    # ==========================================
    # VISUALIZATION AGENT
    # ==========================================

    visualization_result: str
    visualization_evidence: list[dict]
    chart_paths: list[str]

    # ==========================================
    # EXECUTION TRACKING
    # ==========================================

    execution_path: list[str]

    # ==========================================
    # ERROR HANDLING
    # ==========================================

    error: str

    # ==========================================
    # FINAL RESPONSE
    # ==========================================

    final_answer: str
