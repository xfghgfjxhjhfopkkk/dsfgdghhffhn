def test_project_files():
    from pathlib import Path
    assert Path("bot.py").exists()
    assert Path("requirements.txt").exists()
