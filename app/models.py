from django.db import models
import uuid


class Post(models.Model):
    input = models.CharField(
        max_length=255
    )
    output = models.TextField(
    )
    output_title = models.JSONField(
    )
    output_url = models.JSONField(
    )
    session_id = models.UUIDField(
        default=uuid.uuid4,
        editable=False
    )
    created_at = models.DateTimeField(
        auto_now=True
    )
    def __str__(self):
        return self.input