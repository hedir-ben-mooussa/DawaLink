INSERT INTO pharmacie (nom, ville, adresse, de_garde) VALUES
  ('Pharmacie Centrale', 'Tunis', 'Avenue Habib Bourguiba', TRUE),
  ('Pharmacie El Menzah', 'Tunis', 'El Menzah 6', FALSE),
  ('Pharmacie du Lac', 'Tunis', 'Les Berges du Lac', FALSE),
  ('Pharmacie Sahloul', 'Sousse', 'Sahloul 4', TRUE);

INSERT INTO stock (pharmacie_id, medicament, quantite) VALUES
  (1, 'paracetamol', 40), (1, 'ibuprofene', 0),  (1, 'amoxicilline', 12),
  (2, 'paracetamol', 15), (2, 'ibuprofene', 8),  (2, 'omeprazole', 0),
  (3, 'metformine', 25),  (3, 'ibuprofene', 3),  (3, 'omeprazole', 10),
  (4, 'paracetamol', 0),  (4, 'amoxicilline', 6), (4, 'metformine', 9);
