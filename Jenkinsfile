pipeline {
    agent any
    options {
        timestamps()
        disableConcurrentBuilds()
    }
    stages {
        stage('Installer') {
            steps {
                sh 'python3 -m venv venv'
                sh 'venv/bin/pip install -r requirements-dev.txt'
            }
        }
        stage('Entrainer') {
            steps { sh 'venv/bin/python ci/entrainer_ci.py' }
        }
        stage('Tests') {
            steps { sh 'venv/bin/python -m pytest tests/test_ci.py -v --junitxml=rapport.xml' }
            post { always { junit 'rapport.xml' } }
        }
        stage('Image Docker') {
            steps { sh 'docker build -f docker/Dockerfile -t energy-api:$BUILD_NUMBER .' }
        }
        stage('Publier sur GHCR') {
            when { branch 'develop' }
            steps {
                withCredentials([usernamePassword(credentialsId: 'github-pat',
                                                  usernameVariable: 'GH_USER',
                                                  passwordVariable: 'GH_TOKEN')]) {
                    sh '''
                    echo "$GH_TOKEN" | docker login ghcr.io -u "$GH_USER" --password-stdin
                    IMAGE=ghcr.io/$(echo "$GH_USER" | tr A-Z a-z)/energy-api:jenkins-$BUILD_NUMBER
                    docker tag energy-api:$BUILD_NUMBER $IMAGE
                    docker push $IMAGE
                    '''
                }
            }
            post { always { sh 'docker logout ghcr.io' } }
        }
    }
}