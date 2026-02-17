from neo4j import GraphDatabase

class GraphRetriever:
    def __init__(self, uri, user, password):
        self.driver = GraphDatabase.driver(uri, auth=(user, password))

    # def query_graph(self, entity_name):
    #     q = """
    #     MATCH (s:Entity)-[r]->(o:Entity)
    #     WHERE toLower(s.name) CONTAINS toLower($name)
    #        OR toLower(o.name) CONTAINS toLower($name)
    #     RETURN s.name AS subject, r.type AS relation, o.name AS object
    #     LIMIT 20
    #     """
    #     with self.driver.session() as session:
    #         res = session.run(q, name=entity_name)
    #         return [dict(record) for record in res]
    def query_graph(self, entity_name):
        q = """
        MATCH (s:Entity)
        WHERE toLower(s.name) CONTAINS toLower($name)
        OPTIONAL MATCH (s)-[r]->(o:Entity)
        WITH s, r.type AS relationType, collect(distinct o.name) AS relatedObjects, collect(distinct r.source) AS sources
        RETURN 
            s.name AS subject, 
            relationType AS relation, 
            apoc.text.join(relatedObjects, "; ") AS object, 
            apoc.text.join([r IN sources WHERE r IS NOT NULL], "; ") AS source
        LIMIT 30
        """
        with self.driver.session() as session:
            res = session.run(q, name=entity_name)
            return [dict(record) for record in res]

