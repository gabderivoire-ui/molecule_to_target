# EN LOCAL
run-api-local:
	uvicorn requests_api:app --reload --app-dir src/molecule_to_target

docker-build-local:
	docker build -t ${DOCKER_IMAGE}:dev .

docker-run:
	docker run -p 8001:8080 -v ./models:/app/models:ro ${DOCKER_IMAGE}:dev

# DANS LE CLOUD
docker-auth-cloud:
	gcloud auth configure-docker ${GCP_REGION}-docker.pkg.dev

docker-build-cloud:
	docker build --platform linux/amd64 -t ${GAR_IMAGE}:prod .

docker-create-artifact-cloud:
	gcloud artifacts repositories create ${DOCKER_REPO} \
		--repository-format=docker \
		--location=${GCP_REGION} \
		--description="Repository for storing Docker images"

docker-push-cloud:
	docker push ${GAR_IMAGE}:prod

docker-run-cloud:
	gcloud run deploy molecule-to-target \
		--image ${GAR_IMAGE}:prod \
		--region ${GCP_REGION} \
		--allow-unauthenticated \
		--memory 2Gi \
		--port 8080 \
		--set-env-vars="GCP_BUCKET=${GCP_BUCKET}"
