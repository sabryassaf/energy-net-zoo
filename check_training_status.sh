#!/bin/bash
echo "=== TRAINING STATUS CHECK - $(date) ==="
echo ""

# Job queue status - properly count jobs
RUNNING=$(squeue -u $USER | grep -c ' R ')
PENDING=$(squeue -u $USER | grep -c ' PD ')
TOTAL_QUEUE=$(squeue -u $USER | wc -l)
# Subtract 1 for the header line
TOTAL_JOBS=$((TOTAL_QUEUE - 1))

echo "📊 Job Status:"
echo "  Running: $RUNNING"
echo "  Pending: $PENDING"
echo "  Total in queue: $TOTAL_JOBS"
echo ""

# Show all running jobs with details
if [ $RUNNING -gt 0 ]; then
    echo "🔄 Currently Running Jobs:"
    squeue -u $USER | grep ' R ' | while read line; do
        JOB_ID=$(echo $line | awk '{print $1}')
        JOB_NAME=$(echo $line | awk '{print $3}')
        RUNTIME=$(echo $line | awk '{print $6}')
        NODE=$(echo $line | awk '{print $8}')
        echo "  Job $JOB_ID: $JOB_NAME (Runtime: $RUNTIME, Node: $NODE)"
    done
    echo ""
fi

# Get current submission job IDs (the actual jobs we care about)
echo "🎯 Current Submission Progress:"
CURRENT_JOB_IDS=$(squeue -u $USER | grep train_ | awk '{print $1}' | sort -n)
CURRENT_JOB_COUNT=$(echo "$CURRENT_JOB_IDS" | wc -l)

if [ -n "$CURRENT_JOB_IDS" ]; then
    # Get the first job ID to determine submission time
    FIRST_JOB_ID=$(echo "$CURRENT_JOB_IDS" | head -1)
    SUBMISSION_TIME=$(sacct -j $FIRST_JOB_ID --format=Submit --noheader | head -1)
    
    echo "  Submission time: $SUBMISSION_TIME"
    echo "  Total jobs in current submission: $CURRENT_JOB_COUNT"
    
    # Count completed jobs from this specific submission
    COMPLETED_FROM_CURRENT=0
    FAILED_FROM_CURRENT=0
    CANCELLED_FROM_CURRENT=0
    
    for job_id in $CURRENT_JOB_IDS; do
        JOB_STATE=$(sacct -j $job_id --format=State --noheader | head -1)
        case $JOB_STATE in
            "COMPLETED")
                COMPLETED_FROM_CURRENT=$((COMPLETED_FROM_CURRENT + 1))
                ;;
            "FAILED")
                FAILED_FROM_CURRENT=$((FAILED_FROM_CURRENT + 1))
                ;;
            "CANCELLED"|"CANCELLED+")
                CANCELLED_FROM_CURRENT=$((CANCELLED_FROM_CURRENT + 1))
                ;;
        esac
    done
    
    echo "  ✅ Completed: $COMPLETED_FROM_CURRENT"
    echo "  ❌ Failed: $FAILED_FROM_CURRENT"
    echo "  🚫 Cancelled: $CANCELLED_FROM_CURRENT"
    echo "  🔄 Still running/pending: $((CURRENT_JOB_COUNT - COMPLETED_FROM_CURRENT - FAILED_FROM_CURRENT - CANCELLED_FROM_CURRENT))"
    
    # Calculate real progress
    if [ $CURRENT_JOB_COUNT -gt 0 ]; then
        PROGRESS_PERCENT=$((COMPLETED_FROM_CURRENT * 100 / CURRENT_JOB_COUNT))
        echo "  📈 Real progress: $COMPLETED_FROM_CURRENT/$CURRENT_JOB_COUNT ($PROGRESS_PERCENT%)"
    fi
else
    echo "  No training jobs found in current queue"
fi

# Check for progress files
echo ""
echo "📈 Training Progress:"
PROGRESS_FILES=$(find runs/ -name "progress.csv" -newermt "today" 2>/dev/null | wc -l)
RECENT_LOGS=$(find logs/ -name "comprehensive_train_*.out" -newermt "today" 2>/dev/null | wc -l)
echo "  Active progress files: $PROGRESS_FILES"
echo "  Recent log files: $RECENT_LOGS"

# Show latest log entries
if [ $RECENT_LOGS -gt 0 ]; then
    echo ""
    echo "📋 Latest Log Entries:"
    find logs/ -name "comprehensive_train_*.out" -newermt "today" -exec tail -1 {} \; 2>/dev/null | head -3
fi

echo ""
echo "🎯 Progress Summary:"
echo "  Total jobs expected: 75 (5 algorithms × 15 PCS policies)"
echo "  Jobs remaining: $TOTAL_JOBS"
echo "  Real progress from current submission: $COMPLETED_FROM_CURRENT/$CURRENT_JOB_COUNT"

# Time estimates
echo ""
echo "⏱️ Time Estimates:"
if [ $RUNNING -gt 0 ]; then
    # Get runtime of current job
    CURRENT_RUNTIME=$(squeue -u $USER | grep ' R ' | awk '{print $6}' | head -1)
    echo "  Current job runtime: $CURRENT_RUNTIME"
    
    # Estimate remaining time based on current job
    REMAINING_JOBS=$((CURRENT_JOB_COUNT - COMPLETED_FROM_CURRENT - FAILED_FROM_CURRENT - CANCELLED_FROM_CURRENT))
    if [ $REMAINING_JOBS -gt 0 ] && [ -n "$CURRENT_RUNTIME" ]; then
        # Convert runtime to hours for estimation using bc for floating point
        RUNTIME_HOURS=$(echo $CURRENT_RUNTIME | awk -F: '{printf "%.2f", $1 + $2/60 + $3/3600}')
        ESTIMATED_TOTAL=$(echo "$REMAINING_JOBS * $RUNTIME_HOURS" | bc)
        echo "  Remaining jobs: $REMAINING_JOBS"
        echo "  Estimated time remaining: ${ESTIMATED_TOTAL} hours"
    fi
fi

echo ""
