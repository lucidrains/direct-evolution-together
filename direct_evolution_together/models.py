from datetime import timezone

from django.db import models


class Room(models.Model):
    """Metadata for a named private room."""

    slug = models.SlugField(max_length=64, unique=True)
    name = models.CharField(max_length=64)
    description = models.CharField(max_length=280, blank=True, default="")
    worker_token_hash = models.CharField(max_length=64, blank=True, default="")
    external_spec_json = models.TextField(blank=True, default="")
    created_at = models.DateTimeField(auto_now_add=True)

    class Meta:
        ordering = ["created_at", "id"]

    def __str__(self) -> str:
        return f"{self.name} (/p/{self.slug}/)"


class ExternalEvalResult(models.Model):
    """Unified simulation/evaluation consensus record (crowd WASM/WebGPU peers or researcher workers)."""

    room = models.CharField(max_length=64)
    goal = models.CharField(max_length=64)
    island_id = models.IntegerField(default=0)
    generation = models.IntegerField(default=0)
    genome_hash = models.CharField(max_length=32)
    status = models.CharField(max_length=16, default="pending")  # pending | verified | disputed
    attestations_json = models.TextField(default="[]")
    payload_json = models.TextField()
    updated_at = models.DateTimeField(auto_now=True)

    class Meta:
        constraints = [
            models.UniqueConstraint(
                fields=["room", "goal", "island_id", "generation", "genome_hash"],
                name="uniq_external_eval",
            )
        ]
        indexes = [
            models.Index(
                fields=["room", "goal", "island_id", "generation", "status", "id"],
                name="idx_eval_lookup",
            ),
        ]

    def __str__(self) -> str:
        return f"EvalRecord({self.room}/{self.goal}#{self.island_id} g{self.generation} {self.genome_hash} [{self.status}])"


class ContributorTrust(models.Model):
    """Per-room reputation record for crowd WASM/WebGPU simulation contributors."""

    room = models.CharField(max_length=64, db_index=True)
    contributor_id = models.CharField(max_length=64, db_index=True)
    reputation = models.FloatField(default=0.80)
    submissions = models.IntegerField(default=0)
    agreements = models.IntegerField(default=0)
    mismatches = models.IntegerField(default=0)
    quarantined = models.BooleanField(default=False, db_index=True)
    updated_at = models.DateTimeField(auto_now=True)

    class Meta:
        constraints = [
            models.UniqueConstraint(
                fields=["room", "contributor_id"],
                name="uniq_room_contributor_trust",
            )
        ]

    def __str__(self) -> str:
        flag = " [QUARANTINED]" if self.quarantined else ""
        return f"ContributorTrust({self.room}/{self.contributor_id}: rep={self.reputation:.2f}{flag})"


class ChatMessage(models.Model):
    """Persisted room chat message."""

    room = models.CharField(max_length=64)
    username = models.CharField(max_length=24)
    message = models.TextField(max_length=2000)
    created_at = models.DateTimeField(auto_now_add=True)

    class Meta:
        ordering = ["created_at", "id"]
        indexes = [
            models.Index(fields=["room", "created_at", "id"], name="idx_chat_room_created_id"),
        ]

    def to_payload(self) -> dict[str, str]:
        return {
            "username": self.username,
            "message": self.message,
            "timestamp": self.created_at.astimezone(timezone.utc).strftime("%H:%M:%S"),
        }

    def __str__(self) -> str:
        return f"[{self.room}] {self.username}: {self.message[:40]}"


class RoomEvolutionState(models.Model):
    """Persisted room evolution state so server restarts/deploys resume cleanly."""

    room = models.CharField(max_length=64, unique=True)
    state_json = models.TextField()
    updated_at = models.DateTimeField(auto_now=True)

    def __str__(self) -> str:
        return f"EvolutionState({self.room})"


class IslandState(models.Model):
    """Partitioned per-island evolution state so archipelagos (e.g. 250x250) persist in O(1) island rows."""

    room = models.CharField(max_length=64)
    goal = models.CharField(max_length=64)
    island_id = models.IntegerField(default=0)
    generation = models.IntegerField(default=0)
    phase = models.CharField(max_length=16, default="voting")
    sim_completed = models.IntegerField(default=0)
    population_size = models.IntegerField(default=0)
    head_uuid = models.CharField(max_length=16, blank=True, default="")
    best_score = models.FloatField(null=True, blank=True)
    migrants_sent = models.IntegerField(default=0)
    migrants_received = models.IntegerField(default=0)
    state_json = models.TextField()
    updated_at = models.DateTimeField(auto_now=True)

    class Meta:
        constraints = [
            models.UniqueConstraint(
                fields=["room", "goal", "island_id"],
                name="uniq_island_state",
            )
        ]
        indexes = [
            models.Index(fields=["room", "goal", "generation"], name="idx_island_room_goal_gen"),
        ]

    def __str__(self) -> str:
        return f"IslandState({self.room}/{self.goal}#{self.island_id} g{self.generation})"


class IslandMigrationPacket(models.Model):
    """Asynchronous cross-island migration mailbox packet (bounded O(m) migrants per packet)."""

    room = models.CharField(max_length=64)
    goal = models.CharField(max_length=64)
    src_island = models.IntegerField()
    dst_island = models.IntegerField()
    src_generation = models.IntegerField(default=0)
    epoch = models.IntegerField(default=0)
    strategy = models.CharField(max_length=32, blank=True, default="")
    topology = models.CharField(max_length=32, blank=True, default="")
    consumed = models.BooleanField(default=False)
    consumed_at_gen = models.IntegerField(null=True, blank=True)
    genomes_json = models.TextField()
    created_at = models.DateTimeField(auto_now_add=True)

    class Meta:
        indexes = [
            models.Index(
                fields=["room", "goal", "dst_island", "consumed", "id"],
                name="idx_migration_inbox",
            ),
            models.Index(
                fields=["room", "goal", "id"],
                name="idx_migration_room_goal_id",
            ),
        ]

    def __str__(self) -> str:
        st = "consumed" if self.consumed else "pending"
        return f"Migration({self.room}/{self.goal} #{self.src_island}->#{self.dst_island} e{self.epoch} [{st}])"
