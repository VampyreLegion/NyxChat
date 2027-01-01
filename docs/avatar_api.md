# Avatar generation endpoint API docs

Base path: `http://<host>:<listenport>`

---

## 1. Create an avatar generation task

```
POST /api/avatar/task
```

**Content-Type**: `application/json`, or `multipart/form-data` when uploading a file

| param | required | Type | Default | Notes |
|------|------|------|--------|------|
| `model` | Yes | string | - | model type: `wav2lip` / `musetalk` (generatable)  |
| `avatar_id` | Yes | string | - | unique Avatar identifier |
| `video_file` | No | file | - | uploaded video file (multipart), saved to `./data/tmp/` |
| `video_path` | conditional | string | - | local video file path (required when no `video_file` was uploaded)  |
| `img_size` | No | int | 256 | output image size |
| `nosmooth` | No | bool | false | disable face-detection smoothing |
| `bbox_shift` | No | int | 0 | face-box offset (musetalk)  |
| `extra_margin` | No | int | 10 | extra margin around face crops (musetalk)  |
| `pads` | No | string | "0 10 0 0" | padding: top bottom left right (space-separated)  |
| `parsing_mode` | No | string | "jaw" | face parsing mode (musetalk)  |
| `version` | No | string | "v15" | MuseTalk version: `v1` / `v15` |
| `face_det_batch_size` | No | int | 16 | face-detection batch size (wav2lip)  |
| `task_id` | No | string | auto UUID | custom task ID |
| `notifyurl` | No | string | - | callback URL; POSTs on task status changes |

**response**:

```json
{
  "code": 0,
  "msg": "ok",
  "data": {
    "task_id": "uuid-string"
  }
}
```

---

## 2. poll task status

```
GET /api/avatar/task/{task_id}
```

**path param**: `task_id` — the ID returned when the task was created

**response**:

```json
{
  "code": 0,
  "msg": "ok",
  "data": {
    "task_id": "uuid-string",
    "model_type": "musetalk",
    "avatar_id": "avatar1",
    "status": "running",
    "progress": 45,
    "error_msg": "",
    "notify_url": "",
    "start_time": 1713916800.0,
    "end_time": null,
    "duration": 30.5
  }
}
```

`status` takes the values: `pending` → `running` → `completed` / `failed`

`progress`: an integer 0-100

---

## 3. List all tasks

```
GET /api/avatar/tasks
```

**response**:

```json
{
  "code": 0,
  "msg": "ok",
  "data": {
    "tasks": [
      { "task_id": "...", "status": "completed", "progress": 100 },
      { "task_id": "...", "status": "running", "progress": 30 }
    ]
  }
}
```

Sorted by `start_time` descending.

---

## 4. Delete a task

```
DELETE /api/avatar/task/{task_id}
```

**pathparams**: `task_id`

**response**:

```json
// succeeds
{ "code": 0, "msg": "ok", "data": { "msg": "Task deleted" } }

// fails — task not found
{ "code": -1, "msg": "Task not found" }

// fails — task cannot be deleted
{ "code": -1, "msg": "Task is in running state, cannot delete" }
```

Only tasks in `pending` status can be deleted.

---

# avatar managementendpoint

Avatar metadata lives in the `avatars` table of the SQLite DB `data/admin.db`; the file data (`full_imgs/` etc.) is produced by the generation task. `POST /api/avatar` writes metadata and starts generation in one request (equivalent to calling `POST /api/avatar/task`); the task thread updates status, so the frontend just polls `GET /api/avatar/task/{task_id}` for progress.

> `GET /api/avatar` can scan `data/avatars/`: avatars on disk without metadata rows are auto-registered (`status: "completed"`; rows whose generation task is still running keep the task status). This logic lives in `_sync_avatars_from_disk()` and is disabled by default.

## 5. List avatars

```
GET /api/avatar
```

**response**:

```json
{
  "code": 0,
  "msg": "ok",
  "data": {
    "avatars": [
      {
        "avatar_id": "my_avatar_001",
        "name": "my avatar",
        "description": "",
        "model_type": "wav2lip",
        "status": "completed",
        "thumbnail": "http://192.168.1.10:8010/api/avatar/my_avatar_001/thumbnail",
        "created_at": "2026-10-06T12:00:00",
        "updated_at": "2026-10-06T12:05:00"
      }
    ]
  }
}
```

Sorted by `created_at` descending. `status` takes `pending` / `running` / `completed` / `failed` / `''`, written back by the generation task thread.

`thumbnail` is the avatar's full thumbnail URL (ready for `<img src>`), assembled from the current request's scheme/host; an empty string when `data/avatars/<avatar_id>/` has neither `thumbnail.jpg` nor a first frame. The frontend no longer assembles thumbnail URLs itself.

---

## 6. Add an avatar (also triggers generation)

```
POST /api/avatar
```

**Content-Type**: `multipart/form-data` (video upload) or `application/json` (metadata only)

| param | required | Type | Notes |
|------|------|------|------|
| `avatar_id` | Yes | string | unique Avatar identifier (primary key)  |
| `name` | No | string | display name |
| `description` | No | string | description |
| `model` / `model_type` | required with a video | string | model type: `wav2lip` / `musetalk` |
| `video_file` | required with a video | file | avatar video (multipart upload)  |
| `video_path` | No | string | local video path (JSON-mode alternative to `video_file`)  |
| other task params | No | - | same as task creation (`img_size`, `pads`, `nosmooth`, `bbox_shift` etc.) |

With a video: metadata is written as `pending` first, then generation starts; without a video only metadata is written/updated.

**response**:

```json
// with a video: returns the task id
{ "code": 0, "msg": "ok", "data": { "avatar_id": "my_avatar_001", "task_id": "b5f..." } }

// metadata only: task_id is null
{ "code": 0, "msg": "ok", "data": { "avatar_id": "my_avatar_001", "task_id": null } }

// fails — avatar_id is empty
{ "code": -1, "msg": "avatar_id is required" }
```

`avatar_id` updates (upsert) when it already exists; omitted fields keep their previous values.

---

## 7. Update an avatar

```
PUT /api/avatar/{avatar_id}
```

**pathparams**: `avatar_id`

**Content-Type**: `application/json`

Only `name` and `description` may be modified (both optional; omitted fields keep their values). `model_type` and `status` are not editable; generation status is written back by the task thread.

**response**:

```json
{ "code": 0, "msg": "ok", "data": { "avatar_id": "my_avatar_001" } }
```

---

## 8. Get an avatar thumbnail

```
GET /api/avatar/{avatar_id}/thumbnail
```

**pathparams**: `avatar_id`

**response**:

- on success: returns image bytes (`data/avatars/<avatar_id>/thumbnail.jpg`, falling back to `full_imgs/00000000.png`, `Cache-Control: no-store`)
- fails: `{ "code": -1, "msg": "Thumbnail not found" }` (HTTP 404)
- fails: `{ "code": -1, "msg": "Invalid avatar_id" }` (path-traversal guard)

This endpoint's URL is exactly the `thumbnail` field returned by `GET /api/avatar` — the frontend can use it directly.

---

## 9. Delete an avatar

```
DELETE /api/avatar/{avatar_id}
```

**pathparams**: `avatar_id`

**response**:

```json
// succeeds
{ "code": 0, "msg": "ok", "data": { "msg": "Avatar my_avatar_001 deleted" } }

// fails — invalid avatar_id
{ "code": -1, "msg": "Invalid avatar_id" }
```

Deletes the database row and the `data/avatars/<avatar_id>/` directory together (ignored when missing). Irreversible.

---

## useway

The "Use" button on the avatar manager (`web/avatars-en.html`) opens:

```
/index.html?avatar=<avatar_id>
```

The main page reads the `avatar` param, pre-fills "Avatar ID", and sends it with the `/offer` body; the server loads `data/avatars/<avatar_id>` accordingly (the model still comes from the `--model` startup param).

---

## Models and their parameters

| model | specific params | generation module |
|-------|----------|----------|
| `wav2lip` | `face_det_batch_size`, `pads`, `nosmooth`, `img_size` | `avatars/wav2lip/genavatar.py` |
| `musetalk` | `bbox_shift`, `extra_margin`, `parsing_mode`, `version` | `avatars/musetalk/genavatar.py` |

## Generation output

Avatar data is stored under `data/avatars/<avatar_id>/`: `full_imgs/`, `face_imgs/`, `coords.pkl` plus model-specific files. On completion the first frame is saved as `thumbnail.jpg` for the manager page (failures only log a warning and never change task status). Once generated, start the service with `--avatar_id <avatar_id>`.
