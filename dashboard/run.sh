if [ -f pid.txt ]; then
    cat pid.txt | xargs kill -9
fi

rm -f nohup.out
nohup ../.venv/bin/python -u -m streamlit run app.py > streamlit.log 2>&1 &
echo $! > pid.txt
