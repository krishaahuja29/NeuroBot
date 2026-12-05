# NeuroBot - n8n Agentic AI Setup

## Overview

The n8n component handles the decision-making layer of NeuroBot.

It receives predictions from the EEG machine learning model and determines whether a movement command should be executed or the system should wait.

## Workflow Architecture

Python EEG Prediction Server
        |
        v
n8n Webhook
        |
        v
NeuroBot Decision Agent
        |
        v
Respond to Webhook
        |
        v
Robot Command / Simulator

## Folder Structure

- workflows/ - Exported n8n workflow JSON
- agent/ - NeuroBot AI agent instructions
- skills/ - Movement decision rules

## Importing the Workflow

1. Install and start n8n.
2. Open the n8n editor.
3. Import workflows/neurobot_workflow.json.
4. Configure the NeuroBot Decision Agent.
5. Add the agent instructions from agent/neurobot_agent_instructions.md.
6. Configure the required AI model provider and credentials.
7. Configure the webhook connection.
8. Activate the workflow.

## AI Model Configuration

The original NeuroBot agent uses GPT OSS 20B through Groq.

Each team member must configure their own provider credentials in n8n.

Never upload API keys, passwords, or credentials to GitHub.

## Webhook

Webhook method: POST

Webhook path: neurobot-decision

Expected input:
- prediction
- confidence
- previous_prediction
- previous_confidence

## Decision Rules

The agent uses a confidence threshold of 0.85 for movement and a threshold of 0.95 when accepting a conflicting prediction.

REST always results in WAIT.

Only these commands are permitted:
- MOVE_LEFT
- MOVE_RIGHT
- NONE

## Important

The exported workflow references an existing NeuroBot Decision Agent.

The agent instructions and movement decision documentation are provided separately. Importing the workflow alone does not automatically recreate the agent or its external credentials.

Verify the agent configuration before running the complete system.
