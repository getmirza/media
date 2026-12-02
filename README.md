# FastAPI Boilerplate

This FastAPI Boilerplate is designed to provide a robust starting point for building modern web applications. It comes pre-configured with Docker, Traefik for easy deployment, and GitHub Actions for continuous integration. The boilerplate supports both SQL and NoSQL databases through flexible ORM configurations.

## Features

- **FastAPI**: High-performance, easy to learn, fast to code, ready for production
- **Docker and Docker Compose**: Containerization of the application and its dependencies for easy deployment and scaling
- **Traefik Integration**: Simplifies networking and SSL termination
- **GitHub Actions**: Automated testing and deployment
- **ORM Flexibility**: Configurable for use with various ORMs to support both SQL and NoSQL databases

## Requirements

- Docker
- Docker Compose

## Getting Started

To get started with this boilerplate, clone the repository and follow the steps below.

### 1. Clone the Repository

```bash
git clone https://github.com/mahdikiani/FastAPILaunchpad.git
cd FastAPILaunchpad
```

### 2. Build and Run with Docker Compose

```bash
docker-compose up --build
```

This command will build the Docker image and run the containers as specified in your `docker-compose.yml` file. Your FastAPI application will be available at `http://localhost:8000`.

### 3. Accessing the API

Navigate to `http://localhost:8000/docs` in your web browser to view the automatic interactive API documentation provided by Swagger UI.

## Configuration

### Database Configuration

You can configure your database connection in the `config.py` file. This boilerplate is compatible with various ORMs and supports both SQL and NoSQL options.

### Traefik Configuration

To deploy with Traefik, ensure you have Traefik set up on your deployment server or environment. Modify the `traefik.yml` file according to your specific deployment requirements.

### Continuous Integration

GitHub Actions workflows are set up for continuous integration, ensuring that your tests run automatically every time you push changes to your repository.

### License

This project is licensed under the [MIT License](https://github.com/mahdikiani/FastAPILaunchpad/blob/main/LICENSE).

## Memory policy

Every upload and download uses bounded RAM, whatever the file size
(decision of 1 Dec 2026; callers do not need their own workarounds).

- **Per request:** at most about 48 MiB: one 1 MiB chunk, plus one 16 MiB part
  while a large file goes to S3. A measured 500 MB upload adds about 40 MiB
  and a 500 MB download about 6 MiB.
- **Upload:** the body is streamed to a spooled file (RAM up to 8 MiB, then a
  temporary file). Size, SHA-256 and the type (from the first 2 KiB) come
  from that one pass, and a file that crosses its size limit is refused with
  413 while streaming. S3 gets files above 16 MiB as a multipart upload with
  16 MiB parts.
- **Download:** every GET streams in 1 MiB chunks, with and without `Range`.
  The first chunk is read before the response starts, so a missing object
  still answers with a proper error; an object that ends early aborts the
  connection instead of looking complete.
- **Size limits** (env, MiB): `MAX_UPLOAD_VIDEO_MIB` 2048,
  `MAX_UPLOAD_AUDIO_MIB` 1024, `MAX_UPLOAD_IMAGE_MIB` 100,
  `MAX_UPLOAD_OTHER_MIB` 2048, `MAX_UPLOAD_BASE64_MIB` 32 (the base64 route
  carries the whole file in a JSON body; use `/upload` for big files).
- **Parallel large uploads:** `MAX_PARALLEL_LARGE_UPLOADS` (default 2) storage
  writes of files above 16 MiB run at once; the rest wait their turn.
- **Container:** `mem_limit: 1g` and `restart: unless-stopped` in the root
  `docker-compose.yml`.
- **Disk:** the web server first spools the multipart body to a temporary file,
  then Media copies it to its own spool, so an upload uses up to twice its size
  on disk while it runs. Files up to 16 MiB are buffered in RAM on GET so a
  truncated read still becomes a retryable 503.
- NextCloud storage still holds a whole file in RAM (its client takes bytes);
  S3 is the large-file path.
