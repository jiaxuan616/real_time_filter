@echo off
chcp 65001 > nul
cd /d "d:\dyc\project\伪迹\PhysioMotion"
set PYTHON=C:\Users\Administrator\anaconda3\envs\eeg\python.exe

echo ========================================
echo Step 1: Complete filters for sub-6/7/8
echo ========================================
for %%s in (sub-6 sub-7 sub-8) do (
    for %%r in (run-01 run-02 run-03 run-04 run-05 run-06) do (
        if not exist "seg_result\%%s\%%r\preprocessed.fif" (
            echo --- filter %%s %%r ---
            %PYTHON% filter.py --subject %%s --run %%r
        )
    )
)
echo.
echo ========================================
echo Step 2: Incremental visualization (skips existing)
echo ========================================
%PYTHON% visualization.py
echo.
echo ========================================
echo ALL DONE
echo ========================================
pause
