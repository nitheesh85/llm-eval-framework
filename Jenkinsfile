pipeline {
  agent any

  stages {
    stage('Install') {
      steps {
        sh 'python3 -m venv .venv && . .venv/bin/activate && pip install -r requirements.txt'
      }
    }
    stage('Framework tests') {
      steps {
        sh '. .venv/bin/activate && python -m pytest -q'
      }
    }
    stage('Offline eval with regression gate') {
      steps {
        sh '''
          . .venv/bin/activate
          python -m llmeval run suites/support_bot.yaml \
            --provider callable:examples.bots:good_bot \
            --baseline baselines/good.json \
            --report report.json --junit junit.xml
        '''
      }
    }
    stage('Live model eval (main branch)') {
      when { branch 'main' }
      environment { ANTHROPIC_API_KEY = credentials('anthropic-api-key') }
      steps {
        sh '''
          . .venv/bin/activate
          python -m llmeval run suites/support_bot.yaml \
            --provider anthropic --system-prompt prompts/support_v1.txt \
            --report live_report.json --junit live_junit.xml
        '''
      }
    }
  }

  post {
    always {
      junit allowEmptyResults: true, testResults: 'junit.xml,live_junit.xml'
      archiveArtifacts artifacts: 'report.json,live_report.json', allowEmptyArchive: true
    }
  }
}
