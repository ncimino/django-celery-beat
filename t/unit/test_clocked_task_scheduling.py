"""Tests for clocked task scheduling bug.

This module tests the bug where clocked tasks scheduled beyond
SCHEDULE_SYNC_MAX_INTERVAL (5 minutes) are excluded from enabled_models_qs()
and never run after celery beat restarts.

The root cause: Pre-filtering clocked tasks by a 5-minute window assumes
celery beat runs continuously, but restarts reset the window, causing
tasks to be perpetually excluded.
"""
from datetime import timedelta
from itertools import count

import pytest
from django.utils import timezone

from django_celery_beat import schedulers
from django_celery_beat.models import ClockedSchedule, PeriodicTask

_ids = count(0)


class EntryTrackSave(schedulers.ModelEntry):
    """ModelEntry that tracks saves."""

    def __init__(self, *args, **kwargs):
        self.saved = 0
        super().__init__(*args, **kwargs)

    def save(self):
        self.saved += 1
        super().save()


class TrackingScheduler(schedulers.DatabaseScheduler):
    """Scheduler that tracks operations."""

    Entry = EntryTrackSave

    def __init__(self, *args, **kwargs):
        self.flushed = 0
        schedulers.DatabaseScheduler.__init__(self, *args, **kwargs)

    def sync(self):
        self.flushed += 1
        schedulers.DatabaseScheduler.sync(self)


@pytest.mark.django_db
class test_ClockedTaskSchedulingBug:
    """Tests for the clocked task scheduling bug.

    Bug: Clocked tasks scheduled more than 5 minutes in the future
    are excluded from enabled_models_qs() and never run after
    celery beat restarts.
    """

    Scheduler = TrackingScheduler

    @pytest.fixture(autouse=True)
    def setup_scheduler(self, app):
        self.app = app

    def create_clocked_task(self, clocked_time, name=None, **kwargs):
        """Create a clocked task scheduled for the given time."""
        if name is None:
            name = f'clocked_task_{next(_ids)}'

        clocked = ClockedSchedule.objects.create(clocked_time=clocked_time)
        defaults = {
            'task': 'celery.backend_cleanup',
            'clocked': clocked,
            'one_off': True,
            'enabled': True,
        }
        defaults.update(kwargs)
        task = PeriodicTask.objects.create(name=name, **defaults)
        return task

    def test_clocked_task_within_sync_interval_is_included(self):
        """Clocked tasks within 5 minutes should be included."""
        # Schedule task 2 minutes ahead (within 5-minute window)
        future_time = timezone.now() + timedelta(seconds=120)
        task = self.create_clocked_task(future_time)

        scheduler = self.Scheduler(app=self.app)
        qs = scheduler.enabled_models_qs()
        task_names = [t.name for t in qs]

        assert task.name in task_names, (
            "Clocked task within 5min window should be included"
        )

    def test_clocked_task_beyond_sync_interval_is_included(self):
        """CRITICAL: Clocked tasks beyond 5 minutes must be included.

        This is the main regression test for the bug. Tasks scheduled
        more than SCHEDULE_SYNC_MAX_INTERVAL (5 minutes) ahead were
        being excluded from enabled_models_qs() and never picked up
        after celery beat restarts.
        """
        # Schedule task 10 minutes ahead (beyond 5-minute window)
        future_time = timezone.now() + timedelta(seconds=600)
        task = self.create_clocked_task(future_time)

        scheduler = self.Scheduler(app=self.app)
        qs = scheduler.enabled_models_qs()
        task_names = [t.name for t in qs]

        assert task.name in task_names, (
            "BUG: Clocked task scheduled 10min ahead was excluded. "
            "Tasks beyond 5min are dropped after celery beat restarts."
        )

    def test_clocked_task_hours_ahead_is_included(self):
        """Clocked tasks scheduled hours ahead must be included."""
        # Schedule task 4 hours ahead
        future_time = timezone.now() + timedelta(hours=4)
        task = self.create_clocked_task(future_time)

        scheduler = self.Scheduler(app=self.app)
        qs = scheduler.enabled_models_qs()
        task_names = [t.name for t in qs]

        assert task.name in task_names, (
            "BUG: Clocked task scheduled 4 hours ahead was excluded"
        )

    def test_clocked_task_days_ahead_is_included(self):
        """Clocked tasks scheduled days ahead must be included."""
        # Schedule task 7 days ahead
        future_time = timezone.now() + timedelta(days=7)
        task = self.create_clocked_task(future_time)

        scheduler = self.Scheduler(app=self.app)
        qs = scheduler.enabled_models_qs()
        task_names = [t.name for t in qs]

        assert task.name in task_names, (
            "BUG: Clocked task scheduled 7 days ahead was excluded"
        )

    def test_scheduler_restart_simulation(self):
        """Simulate celery beat restart - task must still be included.

        This test simulates the real-world scenario where celery beat
        restarts (due to deployment, container orchestration, OOM, etc.)
        and the task should still be picked up by the new scheduler.
        """
        # Schedule task 4 hours ahead
        future_time = timezone.now() + timedelta(hours=4)
        task = self.create_clocked_task(future_time)

        # First scheduler (initial start)
        scheduler1 = self.Scheduler(app=self.app)
        names1 = [t.name for t in scheduler1.enabled_models_qs()]

        # Second scheduler (simulates restart - new scheduler instance)
        scheduler2 = self.Scheduler(app=self.app)
        names2 = [t.name for t in scheduler2.enabled_models_qs()]

        assert task.name in names1, "Task should be in initial scheduler load"
        assert task.name in names2, (
            "BUG: Task excluded after scheduler restart! "
            "This simulates celery beat restart dropping the task."
        )

    def test_multiple_clocked_tasks_various_times(self):
        """Multiple clocked tasks at various times should all be included."""
        tasks = []

        # Create tasks at various future times
        times = [
            timedelta(minutes=1),   # 1 min ahead
            timedelta(minutes=10),  # 10 min ahead
            timedelta(hours=1),     # 1 hour ahead
            timedelta(hours=12),    # 12 hours ahead
            timedelta(days=1),      # 1 day ahead
            timedelta(days=30),     # 30 days ahead
        ]

        for delta in times:
            future_time = timezone.now() + delta
            task = self.create_clocked_task(future_time)
            tasks.append(task)

        scheduler = self.Scheduler(app=self.app)
        qs = scheduler.enabled_models_qs()
        task_names = [t.name for t in qs]

        for task in tasks:
            assert task.name in task_names, (
                f"BUG: Task {task.name} at {task.clocked.clocked_time} "
                "was excluded from enabled_models_qs()"
            )

    def test_disabled_clocked_task_is_excluded(self):
        """Disabled clocked tasks should be excluded (not a bug)."""
        future_time = timezone.now() + timedelta(minutes=10)
        task = self.create_clocked_task(future_time, enabled=False)

        scheduler = self.Scheduler(app=self.app)
        qs = scheduler.enabled_models_qs()
        task_names = [t.name for t in qs]

        # Disabled tasks should correctly be excluded
        assert task.name not in task_names, (
            "Disabled tasks should be excluded from scheduler"
        )

    def test_past_clocked_task_with_runs_is_excluded(self):
        """Past clocked tasks that have run should be pre-filtered out.

        This verifies that the pre-filtering is still doing useful work -
        it excludes clocked tasks that are in the past AND have already run.
        """
        # Create a task scheduled in the past
        past_time = timezone.now() - timedelta(hours=1)
        clocked = ClockedSchedule.objects.create(clocked_time=past_time)

        # Simulate a task that has already run (total_run_count > 0)
        task = PeriodicTask.objects.create(
            name=f'past_clocked_task_{next(_ids)}',
            task='celery.backend_cleanup',
            clocked=clocked,
            one_off=True,
            enabled=True,
            total_run_count=1,  # Has already run
        )

        scheduler = self.Scheduler(app=self.app)
        qs = scheduler.enabled_models_qs()
        task_names = [t.name for t in qs]

        # Past tasks that have run should be excluded by pre-filtering
        assert task.name not in task_names, (
            "Past clocked tasks that have already run should be excluded"
        )

    def test_past_clocked_task_not_yet_run_is_included(self):
        """Past clocked tasks that haven't run yet should be included.

        Edge case: If a task was scheduled for the past but hasn't run
        (e.g., beat was down), it should still be included so it can run.
        """
        # Create a task scheduled in the past but hasn't run
        past_time = timezone.now() - timedelta(minutes=30)
        clocked = ClockedSchedule.objects.create(clocked_time=past_time)

        task = PeriodicTask.objects.create(
            name=f'past_not_run_task_{next(_ids)}',
            task='celery.backend_cleanup',
            clocked=clocked,
            one_off=True,
            enabled=True,
            total_run_count=0,  # Has NOT run yet
        )

        scheduler = self.Scheduler(app=self.app)
        qs = scheduler.enabled_models_qs()
        task_names = [t.name for t in qs]

        # Past tasks that haven't run should be included
        assert task.name in task_names, (
            "Past clocked tasks that haven't run yet should be included "
            "(they may have been missed while beat was down)"
        )



