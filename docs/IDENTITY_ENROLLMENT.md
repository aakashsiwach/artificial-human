# Owner-asserted identity enrollment

**Status:** first text-only Phase 8 milestone.

The signed-in owner may start the browser camera, capture a local snapshot, and then explicitly confirm “This is me” while entering their own name and optional description. The snapshot is only a local interaction gate; it is not uploaded, processed by the server, or retained.

## Data flow

1. The camera is off until the owner clicks **Enable camera**.
2. The browser requests video-only permission and shows a local preview.
3. The owner captures a local snapshot. The snapshot remains in the current tab.
4. The owner types a name and optional description, checks the owner-assertion box, and grants dedicated identity-enrollment consent.
5. The browser sends only typed text and confirmation booleans to the authenticated `/identity/enrollment` endpoint.
6. The API creates a dedicated `identity_enrollment` grant and a separate one-record `personal_memory` grant, then stores an asserted semantic memory with provenance metadata.
7. The owner can list or delete the enrollment. Deletion or revoking the dedicated grant removes the text memory and associated derived state.

## Explicit non-capabilities

- No image bytes are accepted by the enrollment request model.
- No face detection, face recognition, biometric template, embedding, liveness check, or bystander identification exists.
- A camera frame is not evidence of identity. The stored fact is only what the signed-in owner explicitly asserts.
- No conversation transcript is added to long-term memory by this feature.
- Data is bounded, owner-scoped process memory and resets when the backend process restarts or redeploys.

## Validation

API tests cover missing assertion, successful owner assertion, deletion, consent-revocation cascade, and rejection of unexpected image payload fields. A browser-level network test and deployed smoke test are still required before calling the camera milestone complete.
