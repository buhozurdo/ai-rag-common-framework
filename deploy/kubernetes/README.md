# Despliegue en Kubernetes

Orden recomendado de aplicación:

```bash
kubectl apply -f deploy/kubernetes/deployment.yaml     # crea namespace, Deployment, Service y PDB
kubectl apply -f deploy/kubernetes/configmap.yaml
kubectl create secret generic ai-rag-secrets -n ai-rag --from-env-file=.env
```

Antes de aplicar, reemplaza la imagen en `deployment.yaml` por tu registro y un tag inmutable.
Los probes usan `/healthz` (liveness y startup) y `/readyz` (readiness). `/metrics` está expuesto para Prometheus.
