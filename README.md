# PolicyLens
This repository provides a novel framework for analyzing transport policy through LLMs. The framework enables extraction, construction, and analysis of directed association networks from unstructured news corpora using state-of-the-art LLMs. By identifying policy-relevant events and their interconnected consequences, it systematically maps policy association pathways within transportation governance systems. This approach helps uncover the relational mechanisms behind policy outcomes and supports evidence-based policy design and evaluation.

## Workflow Overview

This framework consists of three integrated components that transform unstructured news data into actionable policy insights:
- LLM-powered Event Detection: Identifies and extracts transport policy-related narratives from large-scale news corpora using advanced prompt engineering and fine-tuning techniques.
- Relation Graph Construction: Builds directed association networks by analyzing semantic relationships between detected events, creating a comprehensive representation of policy dynamics.
- Knowledge Discovery & Analysis: Enables both global network analysis and focused subgraph exploration to uncover systemic patterns and support evidence-based policy evaluation.

![Architecture](./assets/model_architecture.png)

The pipeline begins with data collection from publicly accessible news sources. Through the multi-stage processing approach, raw text is transformed into structured knowledge graphs that capture the complex interplay of transport policy elements, ultimately supporting both academic research and practical policy design.

## Graph Construction
To demonstrate the graph construction pipeline, we provide a complete example showing how raw news text is transformed into structured policy knowledge.

### Processing Pipeline
**Step 1: Topic Filtering**
- Filtering transport policy-related news texts through event detection.

**Step 2: Variable Extraction**
- Using structured prompts, the LLM identifies key policy variables based on causal inference principles
- Extracted elements: treatment (subsidy discontinuation), outcome (operational difficulties), mediators, and confounding factors

**Step 3: Graph Construction**
- The framework infers directed associations between identified variables
- Builds a structured association network capturing policy impact pathways

![Demo](./assets/demo.png)

### Policy Insights
This case demonstrates how our framework:
- Maps the complete pathway from policy intervention to downstream effects
- Reveals multifaceted implications of subsidy policy changes
- Highlights the importance of anticipating unintended consequences in policy design

The example underscores the value of systematic policy impact analysis before implementation.

## Notice on Usage
- This repository corresponds to the research paper: *Reading Between the Lines: Using Large Language Models to Uncover Causal Pathways in Transport Policy*
- The repository is under active organization and will be made publicly available soon.
