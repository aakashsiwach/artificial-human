# Live camera, identity enrollment and visual learning

**Status:** design and safety contract; implementation is not complete.  
**Reviewed:** 2026-11-29

## Goal
Allow the owner to deliberately enable a live camera, show the system a person, state “this is me; my name is …”, and optionally teach a description or context. The organism should learn from an explicitly supplied, provenance-labelled observation and later recall owner-approved information.

The camera is an input sensor, not proof of identity. A face detector can indicate that a face-like region is present; it cannot establish who the person is. Identity is established only by the owner's explicit assertion during enrollment or a separately validated authentication flow.

## Privacy and security invariants
- Camera and microphone are off by default. Starting either requires direct user action and a visible active indicator.
- No camera frame, face crop, face embedding, voiceprint or biometric template may be placed in source code, Git history, public logs, analytics or ordinary conversation logs.
- Do not upload or persist raw frames by default. The current Control Room camera is a local preview and local snapshot only.
- Do not identify, track, label or enrol bystanders. Enrollment is for the signed-in owner only and requires a clear self-identification statement and explicit consent.
- A text description is an owner-confirmed memory, not an automated claim about identity or sensitive traits. Do not infer race, ethnicity, health, religion, sexuality, age or other sensitive attributes from a face.
- Biometric matching, if ever introduced, requires on-device or separately reviewed secure processing, explicit opt-in, encryption, access control, retention limits, deletion/export, spoof/liveness testing and independent privacy/security review. It must not be silently enabled by camera permission.
- Revoking consent must stop the stream, discard in-flight frames and volatile descriptors, and clear associated memory/session references. Provide direct delete-enrollment.
- Camera-derived content must carry source, capture time, confidence, consent ID and whether identity is owner-asserted or machine-inferred. Machine-inferred identity is not enabled in this phase.
- Public deployment must not expose camera payloads or biometric endpoints to unauthenticated callers.

## Intended learning flow
1. Owner signs in to the private Control Room.
2. Owner reads a camera/identity consent notice and grants a dedicated purpose such as camera identity enrollment.
3. Owner explicitly starts the camera. The browser displays a live indicator and local preview.
4. Owner captures a frame locally and confirms “This is me” plus the name to associate with the enrollment.
5. The first safe milestone retains only the owner-asserted name and optional non-sensitive, owner-written description as a consented memory record. It does not retain the image or claim face recognition.
6. A later on-device visual encoder may create a face representation only after a threat model, model/licence review, explicit biometric consent, secure storage design and tests. That representation remains outside Git/source code and is deletable.
7. Owner can review, correct, export or delete the memory, revoke camera consent and clear the current session.
8. Conversations remain volatile unless the owner separately opts into conversation memory. If opted in, save selected turns or a summary with provenance and review controls—not an unbounded hidden transcript.

## Integration contract
- Camera stream remains in the browser. Do not add image bytes to the runtime events API; it accepts bounded numeric sensory vectors and is not an image-upload API.
- Visual observations enter through a versioned perception adapter with explicit modality, timestamp, confidence, source, consent and bounded payload size.
- Adapter is disabled by default and must not block the continuous organism loop.
- Owner-confirmed identity facts use the existing consent-gated consents and memories APIs, with a dedicated purpose and typed memory kind. They are owner memory, not biometric credentials.
- Learning may propose associations or summaries, but inferred memories require review and approval. An observation is not a training example unless the owner explicitly opts in.
- Source code defines encoders, contracts, retention and learning rules. Runtime experience stays in bounded RAM under the current project contract; it is not written into source files automatically.
- Self-development may propose code changes from evaluation gaps, but changes are isolated proposals. Personal memories must never become executable instructions.

## Acceptance tests
- Camera remains off after page load, sign-out, tab close and permission denial.
- No frame leaves the browser in the initial local-preview milestone; network tests prove no image request is sent.
- Consent is purpose-specific; revoked consent blocks enrollment and removes associated memory.
- Owner-asserted name is stored only after explicit confirmation and consent; a frame alone never creates identity.
- A bystander cannot be enrolled through an automatic detector.
- Memory can be listed, corrected, exported and deleted; deletion clears derived volatile indexes and session references.
- No raw image, biometric template, name or private conversation appears in Git diffs, source fixtures, logs, telemetry or public benchmarks.
- Camera failure or slow encoder cannot stall or crash the organism loop.
- Conversation saving is separately opt-in and distinguishable from volatile working memory.
- Future face matching requires false-accept/false-reject, spoofing, demographic performance, drift and deletion tests before release.

## Current implementation boundary
The Control Room supports opt-in local camera preview and a local browser snapshot. It does not upload frames, run face detection/recognition, associate a face with a name or feed camera observations into the organism. The brain response path explicitly reports that conversations are not automatically saved. This is intentional and must not be described as completed camera learning.

See [Safety](SAFETY.md), [Research Charter](RESEARCH_CHARTER.md), [Memory](MEMORY.md), [Continuous Runtime](CONTINUOUS_RUNTIME.md) and [Safe Self-Development](SAFE_SELF_DEVELOPMENT.md).
