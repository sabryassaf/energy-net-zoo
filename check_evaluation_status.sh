#!/bin/bash
echo "=== EVALUATION STATUS CHECK - $(date) ==="
echo ""

# Job queue status for evaluation jobs
EVAL_RUNNING=$(squeue -u $USER | grep -c 'comprehe.* R ')
EVAL_PENDING=$(squeue -u $USER | grep -c 'comprehe.* PD ')
TOTAL_EVAL_QUEUE=$(squeue -u $USER | grep 'comprehe' | wc -l)

echo "📊 Evaluation Job Status:"
echo "  Running: $EVAL_RUNNING"
echo "  Pending: $EVAL_PENDING"
echo "  Total evaluation jobs: $TOTAL_EVAL_QUEUE"
echo ""

# Show evaluation jobs with details
if [ $TOTAL_EVAL_QUEUE -gt 0 ]; then
    echo "🔄 Evaluation Jobs:"
    squeue -u $USER | grep 'comprehe' | while read line; do
        JOB_ID=$(echo $line | awk '{print $1}')
        JOB_NAME=$(echo $line | awk '{print $3}')
        RUNTIME=$(echo $line | awk '{print $6}')
        NODE=$(echo $line | awk '{print $8}')
        REASON=$(echo $line | awk '{for(i=9;i<=NF;i++) printf "%s ", $i; print ""}')
        echo "  Job $JOB_ID: $JOB_NAME (Runtime: $RUNTIME, Node: $NODE)"
        if [ -n "$REASON" ] && [ "$REASON" != "N/A" ]; then
            echo "    Reason: $REASON"
        fi
    done
    echo ""
fi

# Check for evaluation results
echo "📊 Evaluation Results:"
EVAL_RESULTS_DIRS=$(find . -maxdepth 2 -name "*evaluation*results*" -type d 2>/dev/null | wc -l)
RECENT_EVAL_RESULTS=$(find . -maxdepth 2 -name "*evaluation*results*" -type d -newermt "today" 2>/dev/null | wc -l)
EVAL_REPORTS=$(find . -name "evaluation_report.txt" -newermt "today" 2>/dev/null | wc -l)
EVAL_SUMMARIES=$(find . -name "evaluation_summary.json" -newermt "today" 2>/dev/null | wc -l)

echo "  Total evaluation result directories: $EVAL_RESULTS_DIRS"
echo "  Recent evaluation results (today): $RECENT_EVAL_RESULTS"
echo "  Recent evaluation reports: $EVAL_REPORTS"
echo "  Recent evaluation summaries: $EVAL_SUMMARIES"
echo ""

# Show recent evaluation results
if [ $RECENT_EVAL_RESULTS -gt 0 ]; then
    echo "📋 Recent Evaluation Results:"
    find . -maxdepth 2 -name "*evaluation*results*" -type d -newermt "today" 2>/dev/null | head -3 | while read dir; do
        echo "  $(basename $dir)"
        if [ -f "$dir/evaluation_summary.json" ]; then
            echo "    Summary: $(basename $dir)/evaluation_summary.json"
        fi
        if [ -f "$dir/evaluation_report.txt" ]; then
            echo "    Report: $(basename $dir)/evaluation_report.txt"
        fi
    done
    echo ""
fi

# Check evaluation logs
echo "📋 Evaluation Logs:"
EVAL_LOGS=$(find logs/ -name "*comprehensive_eval*" -newermt "today" 2>/dev/null | wc -l)
echo "  Recent evaluation logs: $EVAL_LOGS"

if [ $EVAL_LOGS -gt 0 ]; then
    echo ""
    echo "📋 Latest Evaluation Log Entries:"
    find logs/ -name "*comprehensive_eval*" -newermt "today" -exec tail -1 {} \; 2>/dev/null | head -3
fi

# Show evaluation job history
echo ""
echo "✅ Evaluation Job History (last 24h):"
EVAL_COMPLETED=$(sacct -u $USER --starttime=$(date -d '24 hours ago' +%Y-%m-%d) --format=JobID,JobName,State,Elapsed | grep comprehensive_eval | grep COMPLETED | wc -l)
EVAL_FAILED=$(sacct -u $USER --starttime=$(date -d '24 hours ago' +%Y-%m-%d) --format=JobID,JobName,State,Elapsed | grep comprehensive_eval | grep FAILED | wc -l)
EVAL_CANCELLED=$(sacct -u $USER --starttime=$(date -d '24 hours ago' +%Y-%m-%d) --format=JobID,JobName,State,Elapsed | grep comprehensive_eval | grep CANCELLED | wc -l)

echo "  Completed: $EVAL_COMPLETED"
echo "  Failed: $EVAL_FAILED"
echo "  Cancelled: $EVAL_CANCELLED"

# Show evaluation progress if running
if [ $EVAL_RUNNING -gt 0 ]; then
    echo ""
    echo "🎯 Evaluation Progress:"
    echo "  Expected models to evaluate: 75 (all trained models)"
    echo "  Episodes per model: 50"
    echo "  Total episodes: 3750"
    
    # Get current evaluation job runtime for time estimation
    CURRENT_EVAL_RUNTIME=$(squeue -u $USER | grep 'comprehe.* R ' | awk '{print $6}' | head -1)
    if [ -n "$CURRENT_EVAL_RUNTIME" ]; then
        echo "  Current evaluation runtime: $CURRENT_EVAL_RUNTIME"
        
        # Estimate total evaluation time (assuming linear progress)
        # Convert runtime to hours
        RUNTIME_HOURS=$(echo $CURRENT_EVAL_RUNTIME | awk -F: '{printf "%.2f", $1 + $2/60 + $3/3600}')
        if [ $RUNTIME_HOURS -gt 0 ]; then
            # Estimate based on current progress (assuming 1 model per hour as baseline)
            ESTIMATED_TOTAL_HOURS=$(echo "75 * $RUNTIME_HOURS" | bc)
            echo "  Estimated total evaluation time: ${ESTIMATED_TOTAL_HOURS} hours"
        fi
    fi
    
    # Try to find progress in logs
    LATEST_EVAL_LOG=$(find logs/ -name "*comprehensive_eval*" -newermt "today" 2>/dev/null | tail -1)
    if [ -n "$LATEST_EVAL_LOG" ] && [ -f "$LATEST_EVAL_LOG" ]; then
        echo ""
        echo "📈 Latest Evaluation Progress:"
        tail -5 "$LATEST_EVAL_LOG" | grep -E "(evaluating|completed|progress)" | tail -3
    fi
fi

echo "" 