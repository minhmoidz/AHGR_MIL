# Protecting patient privacy in clinical foundation models: Technical and legal perspectives

paper_id: arxiv:2608.07705v1
tier: T3
source_used: html_arxiv
warning: none

## Intro

Medical foundation models (FMs) are rapidly integrating into clinical decision-making, triage, screening, and public-health planning
(
Gupta et al., 2024
;
McKinney et al., 2020
;
Tomašev et al., 2019
;
Bhargava et al., 2024
)
. Pretrained on large patient cohorts, they can be adapted to data-scarce settings
(
Moor et al., 2023
;
Tham et al., 2025
)
and used to support diagnosis, personalize risk prediction, and streamline clinical workflows with the potential to improve patient outcomes
(
He et al., 2025
;
Sun et al., 2025
)
.
As FMs grow in scale and are adapted more broadly, privacy risk can arise from unintended data leakage, enabling re-identification even when trained on de-identified records
(
Benitez and Malin, 2010
)
. Importantly, the leakage pathways are highly context-dependent: they vary with how a model is shared, where it is deployed, and how it is used. Most clinical FMs are trained on de-identified personal health data
(
Guo et al., 2024
;
Sellergren et al., 2025
;
Guo et al., 2023
)
and deployed through two main pathways: (i) local deployment, and (ii) public release (Figure
1
). In local deployments within healthcare systems, foundation models may be fine-tuned on institutional patient data and accessed by clinicians through secured on-premises or enterprise installations
(
Renc et al., 2024
)
. By contrast, public releases, via web-based interfaces (including general-domain tools used for health purposes)
(
Google Research, 2022
;
OpenAI, 2026
)
, application programming interfaces (APIs), or downloadable model weights and specifications
(
Han et al., 2023
;
Xie et al., 2024
)
, enable external developers, researchers, healthcare providers, and commercial actors to integrate models into downstream applications, build new tools, or further adapt them through fine-tuning and subsequent deployment.
FMs trained on personal health data expand the privacy threat surface because risk arises not only from access to the underlying records, but also from what can be inferred or reconstructed from model outputs. In this study, we focus on the privacy risk of information leakage that stems from model fragility and weakness
(
Carlini et al., 2019
;
Khandelwal et al., 2019
;
Benitez and Malin, 2010
;
Tirumala et al., 2022
)
, rather than from explicitly sophisticated attacks such as social engineering, insider misuse, or targeted model exploitation. These risks are orthogonal to familiar clinical-environment threats such as phishing, credential compromise, and large-scale data breaches (as described in the U.S. Department of Health and Human Services breach portal
(
U.S. Department of Health and Human Services, Office for Civil Rights, 2025
)
), which in practice often provide a simpler and more reliable path to obtain sensitive information than model-centric attacks. However, leakage that occurs through model behaviour are not well addressed by existing regulatory frameworks such as HIPAA (Health Insurance Portability and Accountability Act)
(
U.S. Department of Health and Human Services, Office of the Assistant Secretary for Planning and Evaluation, 1996
)
, the GDPR (General Data Protection Regulation)
(
European Parliament and Council of the European Union, 2016
)
, or commissioned policy reports
(
Novelli et al., 2024
;
Barberá, 2025
)
, because existing frameworks were primarily designed to govern static risks to the direct handling of data (e.g., data collection, access, and disclosure). As such, they tend to adopt a rigid, audit-oriented perspective, rather than accounting for dynamic, model-mediated leakage that can arise through learned parameters and generated outputs.
In this work, we examine the spectrum of leakage mechanisms in medical foundation models, propose a practical framework to assess their privacy risk, situate these risks within current legal regimes, and outline complementary technical and legal mitigation strategies.
First, we introduce a two-dimensional framework for assessing privacy risk in medical foundation models, characterized by i) the amount of prior information required to trigger data leakage, and ii) the type and extent of information that may be revealed. We find that risk occurs at various levels, from leaking pieces of linkable personal information to identifiable personal information, resembling categories recognized in privacy law and data protection regulation. We note that leakage of isolated linkable personal information poses minimal risk to patient privacy, but can be serious because it increases the likelihood of re-identification. Leakage of identifiable personal information represents the highest level of risk, as it directly exposes sensitive patient data.
Second, we situate these risks within existing legal frameworks for patient data protection, focusing on the regulatory landscape in the US and the EU, existing laws (HIPAA, GDPR, EU Artificial Intelligence Act (AIA)). We find that existing legal definitions of privacy protection are underspecified, and call for context-aware assessments grounded in realistic use and leakage scenarios rather than abstract or purely formal criteria
(
Holzenberger and Maxwell, 2025
)
.
Finally, we outline practical mitigation strategies from both legal and technical perspectives, covering data sharing and model access, and highlight emerging legal proposals and potential regulatory adaptations. By proposing a two-dimensional, continuous, and context-aware framework for assessing and addressing privacy risk, we aim to advance the scientific and clinical value of medical FMs while rigorously safeguarding patient privacy.
This review considers literature published up to March 2026, reflecting the state of the field at the time of writing.

## Method

Healthcare foundation models can be categorized by the primary modality (or modalities) they are pretrained on (e.g., clinical text, medical imaging), and this matters for privacy because leakage from each modality can expose different types of sensitive information. These modalities include, but are not limited to, structured electronic health records (EHR)
(
Guo et al., 2024
;
Renc et al., 2024
)
, clinical notes
(
Xie et al., 2025
;
Yang et al., 2022
)
, medical images such as radiology scans
(
Wu et al., 2025
)
, and biological measures
(
Thapa et al., 2026
;
Li et al., 2025
)
. A common FM development pathway aggregates data from multiple providers (e.g., Hospital A/B/C), followed by harmonization, de-identification, and centralized or federated training to produce a foundation model intended for reuse across settings
(
Jeong et al., 2026
)
. In many such pipelines, the pretraining data is de-identified and HIPAA/GDPR compliant
(
Bednarz et al., 2025
)
.
Once trained, models are distributed in several ways (Figure
1
). First, (i)
Local deployment
, where locally deployed copies are hosted within a health system’s secure environment. In such settings, the hospital may use local identifiable data to fine-tune the model, either as a one-time process or continually, but the use is limited to the protected fire-walled/certificate-based system
(
Renc et al., 2024
;
Jun et al., 2026
)
. Alternatively, third-party vendors may acquire clinical data to fine-tune foundation models into downstream products, which are then deployed and integrated into hospital workflows. In such settings, fine-tuning can use identifiable or de-identifiable. In many such settings, deployment is limited to controlled releases within regulated environments, where the model is protected under safeguards similar to those applied to patient data.
The second distribution type is (ii)
Public release
, in which the model is distributed as a web application with a user interface, exposed as a “black-box” service via an application programming interface (API), or released as downloadable weights that can be used as-is or further fine-tuned. These release channels differ materially in who can interrogate the model and under what controls, which in turn shapes the privacy threat surface. For instance, interface-based outputs may produce more heterogeneous outputs due to context loading, session history, and personalization effects, while APIs tend to be more controlled and reproducible
(
Wang et al., 2025
)
. Furthermore, clinical language models are often continually pre-trained or fine-tuned from base models whose data mixture is unknown to developers
(
Sellergren et al., 2025
)
. If these base models include sensitive health-related data, they may unintentionally encode and leak identifiable patient information, even when downstream clinical training data is privacy-compliant.
Overall, differences in data modality, training setup, and model release strategy lead to different privacy risk profiles in healthcare foundation models. Even when models are developed in compliance with HIPAA or GDPR, privacy risks can persist due to model capacity, fine-tuning and model deployment. To systematically analyse these privacy risks across deployment contexts, we introduce a two-axis framework that characterizes how leakage arises and what information may be exposed.
(a)
Foundation model development and release workflow.
De-identified patient data from multiple institutions (e.g., hospitals) is used to pre-train a foundation model (left). For this model, two deployment pathways are shown: (i) Local deployment, where the foundation model is fine-tuned by a healthcare institution or a third-party business to be securely deployed within a hospital, or (ii) public release of the model as open weights or an interface for general users. All stakeholders are assumed to operate within applicable legal frameworks, such as HIPAA, GDPR, and the EU AI Act.
(b)
Two-dimensional privacy risk framework for model-based data leakage.
The framework characterizes privacy risk of data leakage along two orthogonal axes. Axis 1 (x-axis: Prior information) captures what information is required to extract information from a model, ranging from no personal or public information (e.g., demographics, unlinked social media traces) to linkable personal information (e.g. medications, diagnoses). Axis 2 (y-axis: Leaked information) captures what type of information can be extracted from the model, progressing from linkable personal information to identifiable personal information.
Figure 1:
Overview of the deployment workflow and privacy risk framework.
