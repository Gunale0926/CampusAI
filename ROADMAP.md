# SemGPT Development Roadmap

## Sprint 1: Core RAG System Enhancement
**Duration**: 2 weeks

### User Stories
- As a user, I want better document chunking strategies to improve context relevance
- As a user, I want support for more document types (docx, markdown, html)
- As a user, I want to see document processing progress

### Technical Tasks
- [ ] Implement document preprocessing pipeline
- [ ] ~Implement adaptive chunking based on document structure~
- [ ] Add support for Microsoft Word documents using python-docx
- [x] Create progress tracking system for document processing

## Sprint 2: Advanced Retrieval Features
**Duration**: 2 weeks

### User Stories
- As a user, I want to filter searches by document/date
- As a user, I want to rerank retrieved documents by relevance
- As a user, I want to see why specific documents were retrieved

### Technical Tasks
- [ ] Add additional retrieval data (source and page)
- [ ] Implement metadata-based filtering system
- [ ] ~Implement cache for frequently accessed documents~

## Sprint 3: Enhanced UI/UX
**Duration**: 2 weeks

### User Stories
- As a user, I want a more polished chat interface
- As a user, I want to organize documents into collections
- As a user, I want to export chat histories
- As a user, I want keyboard shortcuts

### Technical Tasks
- [ ] Add chat export functionality (Ctrl+C)
- [ ] Implement real-time updates using WebSocket
- [ ] Implement document collections/folders
- [ ] Redesign chat interface with modern components, create keyboard shortcuts
- [ ] ~Add message threading~

## Sprint 4: Advanced Chat Features
**Duration**: 2 weeks

### User Stories
- ~As a user, I want to cite specific document sections~
- As a user, I want multiple conversation threads
- As a user, I want to share conversations

### Technical Tasks
- [ ] Add context window management
- [ ] Create query templates system

## Sprint 5: Performance & Security
**Duration**: 2 weeks

### User Stories
- As a user, I want user authentication

### Technical Tasks
- [ ] Add system monitoring and admin dashboard
- [ ] Optimize vector store operations
- [ ] Create user authentication system
- [ ] Implement rate limiting

## Sprint 6: Integration & Deployment
**Duration**: 2 weeks

### User Stories
- As a school manager, I want to integrate with existing systems (func_call customization)

### Technical Tasks
- [ ] Create Docker deployment

## Success Metrics
- Retrieval latency < 1 second
- Chat response time < 5 seconds
- System uptime > 95%
- User satisfaction score > 3/5

## Risk Management
- Data security and privacy compliance
- Integration with existing systems
- Scalability with increasing users
- Model deployment and updates
