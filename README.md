# Operational-Guardrail

A repository containing specialized tooling for testing AI agents, enforcing security middleware, and verifying complex system operational logic. Operational-Guardrail provides a robust framework for ensuring AI agent reliability, security compliance, and adherence to complex systemic behavioral rules.

## 🚀 Overview

Operational-Guardrail serves as a comprehensive toolkit for governing AI agent systems by embedding critical guardrails and providing sophisticated testing mechanisms. It is designed to enforce security middleware across agent operations, verify complex decision-making processes (e.g., group fixes, output models), and audit system performance through continuous system testing.

This repository integrates infrastructure-as-code for configuration management with specialized Python modules that handle core logic, agent communication, fallback strategies, and system monitoring.

## ✨ Features

*   **AI Agent Testing Suite:** Dedicated testing modules (`test_memory_agent.py`, `test_auth_middleware.py`, etc.) designed to rigorously test the behavior and response reliability of AI agents.
*   **Security Middleware Enforcement:** Implementations for critical security checks and bypass decisions (`harden_bypass_decision.py`, `auth_middleware.py`).
*   **Operational Logic Verification:** Scripts (e.g., `police_logic.py`, `src/agent_quorum.py`) to verify complex distributed system rules and state transitions.
*   **System Benchmarking:** Tools for monitoring and calculating progress against defined operational metrics (`benchmark_progress.py`).
*   **System Component Management:** Infrastructure definitions managed via Terraform, enabling secure and reproducible deployment configurations.
*   **Error Handling and Repair:** Utilities for intelligent handling of parsing and system errors, including repair mechanisms (`parse_with_repair.py`, `group-fixes.py`).

## 🗂️ Repository Structure

The repository is organized into infrastructure planning, core utilities, system logic, and comprehensive testing suites:

*   **`terraform_config.*`:** Defines the infrastructure and deployment configuration.
*   **`src/`:** Contains the core Python logic for agents, network clients, security middleware, and operational routines.
*   **`tests/`:** Houses extensive suites of automated tests covering agent behavior, middleware, and service reliability.
*   **`src/utils/`:** Utility functions providing essential helpers for system interaction, parsing, file management, and error resolution.

## 🛠️ Setup and Installation

Operational-Guardrail is defined with core infrastructure components implemented through Terraform configuration.

### Prerequisites

*   Terraform
*   Python 3.x

### Installation Steps

1.  **Clone the Repository:**
    ```bash
    git clone https://github.com/mohakim1928/Operational-Guardrail.git
    cd Operational-Guardrail
    ```

2.  **Environment Setup (Python):**
    The project relies on executing Python scripts for operational checks and testing.
    ```bash
    # (Install required dependencies, e.g., using a virtual environment)
    python -m venv venv
    source venv/bin/activate
    pip install -r requirements.txt # (Assumes dependency file exists)
    ```

3.  **Infrastructure Setup (Terraform):**
    To deploy the necessary environment, dependencies, and middleware configurations, use the provided Terraform files.
    ```bash
    terraform init
    # Review the module documentation before applying changes
    terraform_module_documentation 
    # Run a planning phase
    terraform plan
    ```

## 🧩 System Components

The architecture of Operational-Guardrail is built upon several critical Python components designed to manage state, enforce policy, and execute tasks:

*   **Core Tools:** Functions related to finding system discrepancies, parsing data with self-healing capabilities, generating configuration, and executing custom checks.
*   **Agent Logic:** Modules defining agent behavior, interaction strategies (`src/agent_quorum.py`), LLM interaction handlers (`src/llm_fallback_agent.py`), and model definitions (`src/talkie_model.py`).
*   **Security & Middleware:** Components governing access control and system bypass management (`src/auth_middleware.py`, `src/police_logic.py`).
*   **Network Layer:** Clients for external services (e.g., `src/network/garmin_client.py`).
*   **Testing Suite:** Extensive test files (`test_ball_motion.py`, `test_circuit_breaker_service.py`, `regression_tests.py`) ensuring that all agent functionalities meet performance and security guardrails before operational deployment.